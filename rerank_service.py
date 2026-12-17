"""Qwen3-VL-Reranker-2B cross-encoder relevance service (CPU, port 8015).

Unlike the WeMM dual-tower scorer, this model performs query-document
interaction and answers "does this document actually answer the query?".
It is therefore used as a *relevance gate / final reorder* stage, never for
first-stage recall (which stays native multimodal).

Start with:
    VRAG_RERANKER_DEVICE=cpu python -u rerank_service.py
"""
from contextlib import asynccontextmanager
import hashlib
import json
import os
import queue
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "search_engine") not in sys.path:
    sys.path.append(str(PROJECT_ROOT / "search_engine"))

from search_engine.config import bind_host, write_text_atomic  # noqa: E402

MODEL_PATH = os.environ.get("VRAG_RERANKER_PATH") or str(PROJECT_ROOT / "Qwen3-VL-Reranker-2B")
CACHE_DIR = Path(os.environ.get(
    "VRAG_CE_CACHE_DIR",
    str(PROJECT_ROOT / "search_engine/corpus/full_index/.ce_cache"),
))
CACHE_SIZE = int(os.environ.get("VRAG_CE_CACHE_SIZE", "4096"))
CE_TEXT_LIMIT = int(os.environ.get("VRAG_CE_TEXT_LIMIT", "160"))
PORT = int(os.environ.get("VRAG_RERANK_PORT", "8015"))

os.environ.setdefault("VRAG_RERANKER_DEVICE", "cpu")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

_lock = threading.Lock()
_infer_lock = threading.Lock()
_cache: "OrderedDict[str, float]" = OrderedDict()
_stats = {"memory_hit": 0, "disk_hit": 0, "computed": 0}
_model: Any = None

_task_queue: "queue.Queue[tuple[str, List[tuple[str, str]]]]" = queue.Queue()
_pending_lock = threading.Lock()
_pending_keys: set = set()


class ScoreRequest(BaseModel):
    query: str
    documents: List[str]
    fast: bool = True


def _key(query: str, doc: str) -> str:
    return hashlib.sha1((query + "\x00" + doc).encode("utf-8")).hexdigest()[:24]


def _disk_path(key: str) -> Path:
    return CACHE_DIR / (key + ".json")


def _cache_put_locked(key: str, value: float) -> None:
    _cache[key] = value
    _cache.move_to_end(key)
    while len(_cache) > CACHE_SIZE:
        _cache.popitem(last=False)


def _load_cached(key: str, record: bool = True) -> Optional[float]:
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            if record:
                _stats["memory_hit"] += 1
            return _cache[key]
    p = _disk_path(key)
    try:
        if p.exists():
            v = float(json.loads(p.read_text(encoding="utf-8"))["score"])
            with _lock:
                _cache_put_locked(key, v)
                if record:
                    _stats["disk_hit"] += 1
            return v
    except (OSError, ValueError, KeyError):
        pass
    return None


def _store(key: str, value: float) -> None:
    with _lock:
        _cache_put_locked(key, value)
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        write_text_atomic(_disk_path(key), json.dumps({"score": value}))
    except OSError as exc:
        print(f"[WARN] CE cache write failed: {exc}")


def _model_instance():
    global _model
    if _model is None:
        from models.Qwen3_VL_Reranking.qwen3_vl_reranker import Qwen3VLReranker

        t0 = time.time()
        _model = Qwen3VLReranker(MODEL_PATH)
        print(f"Cross-encoder ready in {time.time()-t0:.1f}s on {_model.device}", flush=True)
    return _model


@asynccontextmanager
async def lifespan(_app: FastAPI):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _model_instance()
    threading.Thread(target=_worker_loop, daemon=True).start()
    yield


app = FastAPI(title="VRAG cross-encoder relevance service", lifespan=lifespan)


def _worker_loop() -> None:
    """Single background worker: cold-cache queries queue here instead of
    spawning one thread per request (which piles up on _infer_lock)."""
    while True:
        query, pairs = _task_queue.get()
        try:
            _compute_pairs(query, pairs)
        except Exception as exc:
            print(f"[WARN] CE worker failed: {exc}")
        finally:
            with _pending_lock:
                for _, key in pairs:
                    _pending_keys.discard(key)
            _task_queue.task_done()


def _enqueue_missing(query: str, docs: List[str], keys: List[str], missing: List[int]) -> None:
    pairs: List[tuple[str, str]] = []
    with _pending_lock:
        for i in missing:
            key = keys[i]
            if key in _pending_keys:
                continue
            _pending_keys.add(key)
            pairs.append((docs[i], key))
    if pairs:
        _task_queue.put((query, pairs))


@app.get("/health")
def health() -> Dict[str, Any]:
    with _lock:
        stats = dict(_stats)
        cache_size = len(_cache)
    return {
        "status": "ok",
        "model": "Qwen3-VL-Reranker-2B",
        "device": str(_model.device) if _model is not None else "loading",
        "cache": cache_size,
        "disk_cache": len(list(CACHE_DIR.glob("*.json"))) if CACHE_DIR.exists() else 0,
        "stats": stats,
    }


@app.post("/score")
def score(request: ScoreRequest) -> Dict[str, Any]:
    """Score (query, document text) pairs; returns sigmoid relevance in [0,1].

    With fast=True a cache miss returns ``deferred`` instead of blocking the
    caller; the missing pairs are queued to a single background worker.
    """
    docs = [d[:CE_TEXT_LIMIT] for d in request.documents]
    keys = [_key(request.query, d) for d in docs]
    vals = [_load_cached(k) for k in keys]
    missing = [i for i, v in enumerate(vals) if v is None]
    if missing and request.fast:
        _enqueue_missing(request.query, docs, keys, missing)
        return {"scores": None, "deferred": len(missing), "status": "warming"}
    if missing:
        _compute_missing(request.query, docs, keys)
        vals = [_load_cached(k, record=False) for k in keys]
    return {"scores": [float(v) if v is not None else 0.0 for v in vals], "status": "ok"}


def _compute_missing(query: str, docs: List[str], keys: List[str]) -> None:
    pairs = [
        (doc, key)
        for doc, key in zip(docs, keys)
        if _load_cached(key, record=False) is None
    ]
    _compute_pairs(query, pairs)


def _compute_pairs(query: str, pairs: List[tuple[str, str]]) -> None:
    if not pairs:
        return
    with _infer_lock:
        try:
            ce = _model_instance()
            # One pair per forward: CPU batching pads every pair to the longest
            # document, which is slower than N short forwards for mixed lengths.
            for doc, key in pairs:
                if _load_cached(key, record=False) is not None:
                    continue
                scores = ce.process({"query": {"text": query}, "documents": [{"text": doc}]})
                if scores:
                    _store(key, float(scores[0]))
                    with _lock:
                        _stats["computed"] += 1
        except Exception as exc:
            print(f"[WARN] CE scoring failed: {exc}")


if __name__ == "__main__":
    uvicorn.run(app, host=bind_host(), port=PORT, log_level="warning")
