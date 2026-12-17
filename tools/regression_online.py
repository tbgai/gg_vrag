"""Online regression check for the live /search API (instruction-enabled index)."""
from __future__ import annotations

import json
import sys
import time

import requests

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from ab_instruction import POSITIVE, NEGATIVE  # noqa: E402

API = "http://127.0.0.1:8001"


def main() -> None:
    top1_ok = answered = 0
    neg_refused = 0
    latencies = []
    print(f"{'query':<42}{'top1':<34}{'score':>8}{'CE':>8}{'n':>4}{'ms':>7}")
    for q, expected in POSITIVE:
        t0 = time.time()
        r = requests.post(API + "/search", json={"queries": [q], "top_k": 5}, timeout=120)
        r.raise_for_status()
        payload = r.json()["results"][0]
        hits = payload["results"]
        ms = (time.time() - t0) * 1000
        latencies.append(ms)
        if hits:
            answered += 1
        hit = ""
        score = ce = 0.0
        if hits:
            first = hits[0]
            data = first["data"]
            hit = f"{data.get('source_name', '')}@{data.get('location', {}).get('start')}"
            score = float(first.get("score", 0))
            ce = float(first.get("ce_score", 0) or 0)
            start = float(data.get("location", {}).get("start", -999))
            if data.get("source_name") == "DK0E010.mp4" and any(abs(start - e) <= 2 for e in expected):
                top1_ok += 1
        print(f"{q[:40]:<42}{hit[:32]:<34}{score:>8.4f}{ce:>8.3f}{len(hits):>4}{ms:>7.0f}")
    for q in NEGATIVE:
        r = requests.post(API + "/search", json={"queries": [q], "top_k": 5}, timeout=120)
        r.raise_for_status()
        row = r.json()["results"][0]["data"]
        if not row:
            neg_refused += 1
        print(f"{q[:40]:<42}{'REFUSED' if not row else row[0].get('source_name', '')[:32]:<34}"
              f"{'':>8}{'':>8}{len(row):>4}{'':>7}")
    print(f"\ntop1 correct seconds : {top1_ok}/{len(POSITIVE)}")
    print(f"answered (not refused): {answered}/{len(POSITIVE)}")
    print(f"negative refused     : {neg_refused}/{len(NEGATIVE)}")
    print(f"latency              : {min(latencies):.0f}-{max(latencies):.0f} ms "
          f"(avg {sum(latencies)/len(latencies):.0f})")
    out = {"top1_correct": top1_ok, "answered": answered,
           "neg_refused": neg_refused, "latency_avg_ms": sum(latencies) / len(latencies)}
    p = __import__("pathlib").Path(__file__).resolve().parent.parent / ".snapshots" / "pre-instruction-ab" / "online_regression.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved:", p)


if __name__ == "__main__":
    main()
