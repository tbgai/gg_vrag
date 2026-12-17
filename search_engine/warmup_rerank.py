"""Pre-warm the WeMM /score cache with the native media of every indexed chunk.

Without warmup the first query that touches a new image/audio/video chunk pays
~20s to encode it. After warmup every rerank is sub-second (vector cache hit).

    python search_engine/warmup_rerank.py
    python search_engine/warmup_rerank.py --index search_engine/corpus/full_index
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import requests

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from search_engine.config import wemm_doc_instruction, wemm_native_document  # noqa: E402

DEFAULT_URL = "http://127.0.0.1:8013"


def native_document(entry: Dict[str, Any], instruction: str = "") -> Dict[str, Any]:
    return wemm_native_document(entry, instruction)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", default="search_engine/corpus/full_index")
    parser.add_argument("--url", default=os.environ.get("VRAG_WEMM_URL", DEFAULT_URL))
    parser.add_argument("--dimension", type=int, default=2048)
    parser.add_argument(
        "--allow-video", action="store_true",
        help="Also encode video clips (slow, can stall live queries). Run only when idle.",
    )
    args = parser.parse_args()

    index = Path(args.index)
    if not index.is_absolute():
        index = ROOT / index
    chunks = index / "chunks.jsonl"
    if not chunks.exists():
        sys.exit(f"Missing {chunks}. Build the index first.")

    instruction = wemm_doc_instruction()
    documents: List[Dict[str, Any]] = []
    for line in chunks.open(encoding="utf-8"):
        if line.strip():
            documents.append(native_document(json.loads(line), instruction))
    print(f"Sending {len(documents)} native media items to {args.url}/warmup "
          f"(instruction={instruction!r}) ...", flush=True)

    base = args.url.rstrip("/")
    resp = requests.post(
        base + "/warmup",
        json={"documents": documents, "dimension": args.dimension,
             "allow_video": args.allow_video},
        timeout=60,
    )
    resp.raise_for_status()
    print("warmup started:", resp.json(), flush=True)

    last = -1
    while True:
        time.sleep(3)
        health = requests.get(base + "/health", timeout=10).json()
        state = health["warmup"]
        done = state["done"]
        if done != last:
            print(f"  {done}/{state['total']} (cache={health['cache']})", flush=True)
            last = done
        if not state["running"]:
            break
    print("warmup finished", flush=True)


if __name__ == "__main__":
    main()
