"""A/B test for the official WeMM task-specific instruction prefix.

Isolated from the live index: builds shadow document vectors via /embed and
scores them with cosine similarity against a fixed regression question set.
No index file, service config or running service is modified.

Groups:
  A  baseline        - no instruction on either side (current production)
  B  query-only       - instruction on the query side only (zero rebuild cost)
  C  shared-generic   - same generic instruction on both sides
  D  video-aware      - retrieval-intent query + video-specific doc instruction
                          (all non-video chunks keep the shared-generic vector)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parent.parent
CHUNKS = ROOT / "search_engine" / "corpus" / "full_index" / "chunks.jsonl"
BASE = "http://127.0.0.1:8013"
DIM = 2048

GENERIC = "Represent this content for retrieval."
QUERY_INTENT = "Retrieve the multimedia clip that best answers this query."
DOC_BY_TYPE = {
    "video": "Represent this video together with its soundtrack for retrieval.",
    "audio": "Represent this audio recording for retrieval.",
    "image": "Represent this image for retrieval.",
    "text": GENERIC,
    "table": GENERIC,
}

# (query, acceptable start seconds). Derived from the DK0E010.mp4 ASR windows.
POSITIVE = [
    ("第31届上海电视节白玉兰奖最佳综艺节目花落谁家", [60.84]),
    ("颁奖嘉宾王耀庆和戴斯在台上聊了什么", [16.97]),
    ("得奖的是喜人奇妙夜第二季", [79.12]),
    ("喜欢看有活人感的综艺，观众看了会特别开心", [44.91]),
    ("文化类综艺可以领略中国的自然风光", [44.91, 60.84]),
    ("主持人说接下来要颁发最佳综艺节目奖", [0.0, 60.84]),
    ("各位晚上好，我是王耀庆", [16.97]),
    ("您比较喜欢看什么样的综艺", [34.47]),
    ("我其实挺喜欢看文化类的综艺", [44.91]),
    ("所有找我上的综艺我都特别喜欢", [34.47]),
    ("让我们有请演员王耀庆、戴思", [0.0]),
    ("第31届白玉兰奖最佳综艺节目滑落谁家", [60.84, 79.12]),
    ("得奖的还有中华考官", [79.12]),
    ("给自己长长知识，领略中国自然风光", [60.84]),
]
NEGATIVE = [
    "今天北京天气怎么样",
    "如何训练一个深度神经网络做图像分类",
]


def doc_item(row: dict) -> dict:
    """Reproduce SearchEngine._encode_documents item construction exactly."""
    kind = row.get("type")
    item: dict = {}
    if kind in ("text", "table"):
        item["text"] = row.get("content", "")
    elif kind == "audio":
        item["audio"] = row.get("file_path") or row.get("source_path")
        if row.get("transcript"):
            item["text"] = row["transcript"]
    elif kind == "image":
        item["image"] = row.get("file_path")
    elif kind == "video":
        item["video"] = row.get("file_path")
        item["use_audio_in_video"] = True
        if row.get("transcript"):
            item["text"] = row["transcript"]
    else:
        item["text"] = row.get("content", row.get("preview", ""))
    return item


def embed(items: list[dict], instruction: str | None, batch: int = 8) -> np.ndarray:
    out = []
    for start in range(0, len(items), batch):
        chunk = items[start:start + batch]
        if instruction:
            chunk = [{**x, "instruction": instruction} for x in chunk]
        r = requests.post(BASE + "/embed", json={
            "items": chunk, "dimension": DIM, "priority": "low",
        }, timeout=900)
        r.raise_for_status()
        out.extend(r.json()["embeddings"])
    arr = np.asarray(out, dtype=np.float32)
    arr /= np.clip(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8, None)
    return arr


def is_hit(row: dict, expected: list[float]) -> bool:
    if row.get("source_name") != "DK0E010.mp4":
        return False
    start = float(row.get("start", row.get("location", {}).get("start", -999)))
    return any(abs(start - e) <= 2.0 for e in expected)


def evaluate(name: str, docs: np.ndarray, queries: np.ndarray, rows: list[dict]) -> dict:
    sims = queries @ docs.T
    top1 = recall5 = 0
    for i, (q, expected) in enumerate(POSITIVE):
        order = np.argsort(-sims[i])
        if is_hit(rows[order[0]], expected):
            top1 += 1
        if any(is_hit(rows[j], expected) for j in order[:5]):
            recall5 += 1
    neg_start = len(POSITIVE)
    neg_top = float(np.max(sims[neg_start:, :], axis=1).mean())
    pos_top = float(np.max(sims[:neg_start, :], axis=1).mean())
    result = {
        "group": name,
        "top1": f"{top1}/{len(POSITIVE)}",
        "recall5": f"{recall5}/{len(POSITIVE)}",
        "pos_peak": round(pos_top, 4),
        "neg_peak": round(neg_top, 4),
        "margin": round(pos_top - neg_top, 4),
    }
    return result


def main() -> None:
    rows = [json.loads(line) for line in CHUNKS.read_text(encoding="utf-8").splitlines() if line.strip()]
    docs_items = [doc_item(r) for r in rows]
    all_queries = [q for q, _ in POSITIVE] + NEGATIVE
    query_items = [{"text": q} for q in all_queries]
    print(f"corpus={len(rows)} chunks, questions={len(POSITIVE)}+{len(NEGATIVE)}", flush=True)

    groups = {
        "A baseline": (None, None, None),
        "B query-only": (None, QUERY_INTENT, None),
        "C shared-generic": (GENERIC, GENERIC, None),
        "D video-aware": (GENERIC, QUERY_INTENT, {"video": DOC_BY_TYPE["video"]}),
    }
    # Cache document matrices by their (instruction) signature.
    doc_cache: dict[str, np.ndarray] = {}
    results = []
    for name, (doc_instr, q_instr, per_type) in groups.items():
        t0 = time.time()
        if per_type:
            # Start from the shared-generic matrix, override only the listed
            # modalities. This is exactly what a production per-type override
            # would do, and every vector here is already in the disk cache.
            base_sig = doc_instr or "none"
            if base_sig not in doc_cache:
                doc_cache[base_sig] = embed(docs_items, doc_instr)
            matrix = doc_cache[base_sig].copy()
            for key, instr in per_type.items():
                idx = [i for i, r in enumerate(rows) if r.get("type") == key]
                if idx:
                    matrix[idx] = embed([docs_items[i] for i in idx], instr)
        else:
            sig = doc_instr or "none"
            if sig not in doc_cache:
                doc_cache[sig] = embed(docs_items, doc_instr)
            matrix = doc_cache[sig]
        qv = embed(query_items, q_instr)
        res = evaluate(name, matrix, qv, rows)
        res["seconds"] = round(time.time() - t0, 1)
        results.append(res)
        print(json.dumps(res, ensure_ascii=False), flush=True)

    print("\n=== SUMMARY ===")
    print(f"{'group':<20}{'top1':>8}{'R@5':>8}{'posPeak':>10}{'negPeak':>10}{'margin':>10}{'sec':>8}")
    for r in results:
        print(f"{r['group']:<20}{r['top1']:>8}{r['recall5']:>8}{r['pos_peak']:>10}"
              f"{r['neg_peak']:>10}{r['margin']:>10}{r['seconds']:>8}")
    out = ROOT / ".snapshots" / "pre-instruction-ab" / "ab_results.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    sys.exit(main())
