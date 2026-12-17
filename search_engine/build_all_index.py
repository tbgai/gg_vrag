#!/usr/bin/env python3
"""One-shot pipeline: chunk corpus -> embed chunks -> build FAISS index.

    python search_engine/build_all_index.py \
        --input search_engine/corpus/all \
        --output search_engine/corpus/all_index
"""

import argparse
import sys
from pathlib import Path

SEARCH_DIR = Path(__file__).resolve().parent
ROOT = SEARCH_DIR.parent
sys.path.insert(0, str(ROOT))

from search_engine.ingest import ingest  # noqa: E402
from search_engine.search_engine import SearchEngine  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a chunk-level multimodal index")
    parser.add_argument("--input", default="search_engine/corpus/all")
    parser.add_argument("--output", default="search_engine/corpus/all_index")
    parser.add_argument("--model", default="Qwen3-VL-Embedding-2B")
    parser.add_argument("--asr-model", default="tiny")
    parser.add_argument("--window", type=float, default=10.0)
    parser.add_argument("--bs", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    inp = ROOT / args.input if not Path(args.input).is_absolute() else Path(args.input)
    out = ROOT / args.output if not Path(args.output).is_absolute() else Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    jsonl = out / "chunks.jsonl"

    if args.force or not jsonl.exists():
        ingest(inp, jsonl, asr_model=args.asr_model, window=args.window)
    else:
        print(f"Reusing existing chunks: {jsonl}")

    engine = SearchEngine(args.model)
    engine.build_index(jsonl, out, bs=args.bs, force=args.force)
    engine.load_index(out)

    for query in ["Qwen3 Max 大模型", "数据中心安全服务"]:
        print(f"\nQUERY: {query}")
        for hit in engine.search([query], top_k=3)[0]["results"]:
            data = hit["data"]
            print(
                f"  {hit['score']:.4f} {data['type']:5s} "
                f"{data.get('source_name', '')} {data.get('location', {})}"
            )


if __name__ == "__main__":
    main()
