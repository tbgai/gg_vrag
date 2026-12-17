"""Native omnimodal embedding + scoring service (WeMM-Embedding-Omni-3B).

Runs in the isolated .venv-wemm environment (transformers==5.11.0) so the
main VRAG environment stays on transformers 5.27 for Qwen3-VL / reranker.

    .venv-wemm/Scripts/python.exe wemm_service.py

Endpoints:
    GET  /health
    POST /embed  {"items": [{"text": "..."}, {"audio": "path.mp3"},
                            {"video": "path.mp4", "use_audio_in_video": true}],
                  "dimension": 2048, "priority": "high|normal|low"}
    POST /score  {"query": {"text": "..."},
                  "documents": [{"image": "..."}, {"audio": "..."},
                                {"video": "...", "use_audio_in_video": true}],
                  "dimension": 2048, "apply_logit_scale": false}
    POST /warmup {"documents": [...], "dimension": 2048}
    POST /warmup/cancel

WeMM-Embedding-Omni is a bi-encoder; the official scoring recipe is to embed
the query and each document in the shared space and rank by cosine similarity
(``encoder.similarity(query_embeddings, document_embeddings)``). /score does
exactly that, over native media rather than ASR transcripts.

Performance notes (Dec 2026):
  * One 3B model on one GPU => a single inference gate, not one lock per task.
    Query traffic (high) always preempts background index builds (low).
  * Vectors are cached on disk as well as in RAM, so a service restart no
    longer invalidates the ~9-minute warmup.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

# transformers 5.11 + newer global `kernels` package conflict at import time.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from search_engine.config import bind_host  # noqa: E402

MODEL_PATH = os.environ.get("VRAG_WEMM_MODEL", str(ROOT / "WeMM-Embedding-Omni-3B"))
PORT = int(os.environ.get("VRAG_WEMM_PORT", "8013"))
# Higher-fidelity image used only at rerank time (index uses 512px copies).
RERANK_MAX_SIDE = int(os.environ.get("VRAG_RERANK_MAX_SIDE", "1024"))
VECTOR_CACHE_SIZE = int(os.environ.get("VRAG_WEMM_CACHE", "256"))
# Persistent vector cache: survives service restarts.
VECTOR_CACHE_DIR = Path(
    os.environ.get(
        "VRAG_WEMM_VECTOR_CACHE",
        str(ROOT / "search_engine" / "corpus" / "full_index" / ".vector_cache"),
    )
)
VECTOR_CACHE_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="WeMM Omni Embedding", version="1.2")
_cache_lock = threading.Lock()  # short critical section: dict/bookkeeping only
_vector_cache: "OrderedDict[Tuple[str, int], torch.Tensor]" = OrderedDict()
_media_cache: Dict[str, str] = {}
_media_lock = threading.Lock()
_cache_stats: Dict[str, int] = {"memory_hit": 0, "disk_hit": 0, "computed": 0}
_warmup_lock = threading.Lock()


class InferenceScheduler:
    """Serialize model forward passes while letting queries preempt builds.

    ``high``   : /score and query embeddings from the search API
    ``normal`` : default /embed
    ``low``    : index building and /warmup background work

    A low/normal caller yields whenever a high-priority caller is waiting, so
    the worst-case query stall is one single media encoding (~10s) instead of
    an entire build (~9min).
    """

    def __init__(self, quiet_window: float = 2.0) -> None:
        self._cond = threading.Condition()
        self._busy = False
        self._high_waiting = 0
        self._last_high_at = time.time()
        self._quiet_window = quiet_window
        self._stats: Dict[str, int] = {"high": 0, "normal": 0, "low": 0, "yielded": 0}

    @contextmanager
    def acquire(self, priority: str = "normal") -> Iterator[None]:
        if priority not in ("high", "normal", "low"):
            priority = "normal"
        with self._cond:
            if priority == "high":
                self._high_waiting += 1
                self._last_high_at = time.time()
            try:
                while True:
                    waiting = self._busy or (priority != "high" and self._high_waiting > 0)
                    # Background builds start a ~10s media forward pass only
                    # after query traffic has been quiet for quiet_window.
                    cooling = (
                        priority == "low"
                        and (time.time() - self._last_high_at) < self._quiet_window
                    )
                    if not waiting and not cooling:
                        break
                    if priority != "high" and (self._high_waiting > 0 or cooling):
                        self._stats["yielded"] += 1
                    self._cond.wait(timeout=0.2)
                self._busy = True
                self._stats[priority] += 1
            finally:
                if priority == "high":
                    self._high_waiting -= 1
                    self._last_high_at = time.time()
        try:
            yield
        finally:
            with self._cond:
                self._busy = False
                self._cond.notify_all()

    def stats(self) -> Dict[str, Any]:
        with self._cond:
            return {
                "busy": self._busy,
                "high_waiting": self._high_waiting,
                "quiet_window": self._quiet_window,
                "seconds_since_query": round(time.time() - self._last_high_at, 1),
                **self._stats,
            }


scheduler = InferenceScheduler(
    quiet_window=float(os.environ.get("VRAG_WEMM_BUILD_QUIET_WINDOW", "2.0"))
)

from transformers import AutoModel, AutoProcessor  # noqa: E402

print(f"Loading WeMM model from {MODEL_PATH} ...", flush=True)
processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModel.from_pretrained(
    MODEL_PATH, trust_remote_code=True, dtype=torch.bfloat16, attn_implementation="sdpa"
).eval().to("cuda" if torch.cuda.is_available() else "cpu")
device = model.get_input_embeddings().weight.device
# CLIP-style learnable temperature shipped with the checkpoint (exp(3.96875) ~= 53).
LOGIT_SCALE = float(torch.exp(model.logit_scale.weight.detach()).item()) if hasattr(model, "logit_scale") else 1.0
print(
    f"WeMM ready on {device}, logit_scale={LOGIT_SCALE:.3f}, "
    f"persistent cache={VECTOR_CACHE_DIR}",
    flush=True,
)


class EmbedRequest(BaseModel):
    items: List[Dict[str, Any]]
    dimension: int = 2048
    # Build pipelines set "low"; search API query embeddings default to "high".
    priority: str = "normal"


class ScoreRequest(BaseModel):
    query: Dict[str, Any]
    documents: List[Dict[str, Any]]
    dimension: int = 2048
    apply_logit_scale: bool = False
    # When a document vector is not cached yet, return "deferred" instead of
    # holding the inference gate for ~10s per media item. The client keeps the
    # FAISS order and warms the cache in the background, so index builds never
    # slow down live queries.
    fast: bool = True


class WarmupRequest(BaseModel):
    documents: List[Dict[str, Any]]
    dimension: int = 2048
    # A single video forward pass can hold the inference gate for minutes and
    # stall high-priority queries (measured: 120s timeout). Automatic deferred
    # warming therefore only touches cheap text/image/audio items; video warming
    # must be requested explicitly via ``allow_video=True`` with no query load.
    allow_video: bool = False


_warmup_state: Dict[str, Any] = {"running": False, "total": 0, "done": 0, "cancel": False}


def _downscale_image(path: str) -> str:
    """Return a capped-resolution copy for reranking (index uses 512px)."""
    try:
        st = Path(path).stat()
        fingerprint = f"{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        fingerprint = "missing"
    key = f"{path}|{fingerprint}|{RERANK_MAX_SIDE}"
    with _media_lock:
        cached = _media_cache.get(key)
        if cached:
            return cached
    try:
        from PIL import Image

        src = Path(path)
        with Image.open(src) as img:
            img = img.convert("RGB")
            w, h = img.size
            if max(w, h) <= RERANK_MAX_SIDE:
                with _media_lock:
                    _media_cache[key] = path
                return path
            img.thumbnail((RERANK_MAX_SIDE, RERANK_MAX_SIDE), Image.LANCZOS)
            cache_dir = ROOT / ".rerank_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            out = cache_dir / (hashlib.sha1(key.encode("utf-8")).hexdigest()[:16] + ".jpg")
            with _media_lock:
                if out.is_file() and out.stat().st_size > 0:
                    _media_cache[key] = out.as_posix()
                    return _media_cache[key]
            tmp = out.with_name(f"{out.stem}.{os.getpid()}.{threading.get_ident()}.jpg")
            try:
                img.save(tmp, quality=90)
                os.replace(tmp, out)
            finally:
                if tmp.exists():
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
            with _media_lock:
                _media_cache[key] = out.as_posix()
            return out.as_posix()
    except Exception as exc:
        print(f"[WARN] image downscale failed for {path}: {exc}", flush=True)
        with _media_lock:
            _media_cache[key] = path
        return path


def _build_kwargs(item: Dict[str, Any], rerank: bool = False) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {}
    for key in ("text", "image", "audio", "video"):
        if key in item and item[key] is not None:
            value = item[key]
            if key == "image" and rerank and isinstance(value, str) and not value.startswith(("http://", "https://")):
                value = _downscale_image(value)
            kwargs[key] = value
    if "use_audio_in_video" in item:
        kwargs["use_audio_in_video"] = bool(item["use_audio_in_video"])
    elif "video" in kwargs and rerank:
        # Native video scoring must include the soundtrack.
        kwargs["use_audio_in_video"] = True
    # Official WeMM processor supports a task-specific instruction as a
    # protected prefix. It is part of the cache key, so instruction variants
    # never collide with the baseline vectors.
    if item.get("instruction"):
        kwargs["instruction"] = str(item["instruction"])
    if not any(k in kwargs for k in ("text", "image", "audio", "video")):
        raise HTTPException(status_code=400, detail=f"empty embed item: {item}")
    return kwargs


def _disk_key(kwargs: Dict[str, Any], dimension: int) -> str:
    """Content-aware cache key; changed media files invalidate their vector."""
    payload: Dict[str, Any] = {"kwargs": kwargs, "dimension": dimension}
    for key in ("image", "audio", "video"):
        value = kwargs.get(key)
        if isinstance(value, str) and not value.startswith(("http://", "https://", "data:")):
            try:
                stat = Path(value).stat()
                payload[key + "_fp"] = [stat.st_size, int(stat.st_mtime)]
            except OSError:
                pass
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:24]


def _disk_path(kwargs: Dict[str, Any], dimension: int) -> Path:
    return VECTOR_CACHE_DIR / (_disk_key(kwargs, dimension) + ".json")


def _memory_put(key: Tuple[str, int], vector: torch.Tensor) -> None:
    tensor = vector.detach().to("cpu", dtype=torch.float32)
    with _cache_lock:
        _vector_cache[key] = tensor
        _vector_cache.move_to_end(key)
        while len(_vector_cache) > VECTOR_CACHE_SIZE:
            _vector_cache.popitem(last=False)


def _memory_get(key: Tuple[str, int]) -> torch.Tensor | None:
    with _cache_lock:
        if key not in _vector_cache:
            return None
        _vector_cache.move_to_end(key)
        _cache_stats["memory_hit"] += 1
        return _vector_cache[key]


def _disk_load(path: Path) -> torch.Tensor | None:
    try:
        with path.open("r", encoding="utf-8") as fh:
            values = json.load(fh)["vector"]
        with _cache_lock:
            _cache_stats["disk_hit"] += 1
        return torch.tensor(values, dtype=torch.float32)
    except Exception:
        return None


def _disk_save(path: Path, vector: torch.Tensor) -> None:
    try:
        # The cache dir can be removed while the service is running (e.g.
        # corpus/index reset); recreate it lazily instead of failing forever.
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(
            f"{path.stem}.{os.getpid()}.{threading.get_ident()}.json.tmp"
        )
        try:
            with tmp.open("w", encoding="utf-8") as fh:
                json.dump({"vector": vector.detach().cpu().tolist()}, fh)
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
    except Exception as exc:
        print(f"[WARN] disk cache write failed for {path.name}: {exc}", flush=True)


def _encode(
    kwargs: Dict[str, Any],
    dimension: int,
    priority: str = "normal",
    take_gate: bool = True,
) -> torch.Tensor:
    """Encode one item, with memory -> disk -> model fallback.

    ``take_gate=False`` is used by /score, which holds the high-priority gate
    for the whole request so no build task can interleave between documents.
    """
    key = (json.dumps(kwargs, ensure_ascii=False, sort_keys=True), dimension)
    hit = _memory_get(key)
    if hit is not None:
        return hit
    path = _disk_path(kwargs, dimension)
    hit = _disk_load(path)
    if hit is not None:
        _memory_put(key, hit)
        return hit

    def compute() -> torch.Tensor:
        # Double-check inside the gate: another thread may have just produced it.
        hit = _memory_get(key)
        if hit is not None:
            return hit
        hit = _disk_load(path)
        if hit is not None:
            _memory_put(key, hit)
            return hit
        print(f"[embed] {kwargs}", flush=True)
        inputs = processor(**kwargs)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            vector = model(**inputs, dimension=dimension).embeddings.float()[0]
        vector = torch.nn.functional.normalize(vector, p=2, dim=-1).cpu()
        _memory_put(key, vector)
        _disk_save(path, vector)
        with _cache_lock:
            _cache_stats["computed"] += 1
        return vector

    if take_gate:
        with scheduler.acquire(priority):
            return compute()
    return compute()


def _is_cached(kwargs: Dict[str, Any], dimension: int) -> bool:
    key = (json.dumps(kwargs, ensure_ascii=False, sort_keys=True), dimension)
    with _cache_lock:
        if key in _vector_cache:
            return True
    return _disk_path(kwargs, dimension).exists()


# Endpoints are plain ``def`` (not ``async def``): FastAPI then runs them in a
# threadpool, so a 10s media forward pass never blocks the event loop. /health
# stays responsive and query/high-priority requests can actually preempt builds.
@app.get("/health")
def health() -> Dict[str, Any]:
    with _cache_lock:
        cache_stats = dict(_cache_stats)
        cache_len = len(_vector_cache)
    with _warmup_lock:
        warmup_state = dict(_warmup_state)
    disk_files = len(list(VECTOR_CACHE_DIR.glob("*.json"))) if VECTOR_CACHE_DIR.exists() else 0
    return {
        "status": "ok",
        "model": MODEL_PATH,
        "device": str(device),
        "dimension": 2048,
        "scoring": True,
        "logit_scale": LOGIT_SCALE,
        "cache": cache_len,
        "disk_cache": disk_files,
        "cache_stats": cache_stats,
        "scheduler": scheduler.stats(),
        "warmup": warmup_state,
    }


@app.post("/embed")
def embed(request: EmbedRequest) -> Dict[str, Any]:
    if not request.items:
        raise HTTPException(status_code=400, detail="items must not be empty")
    results: List[List[float]] = []
    # One item per gate acquisition: a query can slip between build items.
    for item in request.items:
        kwargs = _build_kwargs(item)
        try:
            results.append(_encode(kwargs, request.dimension, priority=request.priority).tolist())
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"embed failed for {item}: {exc}") from exc
    return {"embeddings": results}


@app.post("/score")
def score(request: ScoreRequest) -> Dict[str, Any]:
    """Native omnimodal reranking: cosine(query, document) in WeMM space."""
    if not request.documents:
        raise HTTPException(status_code=400, detail="documents must not be empty")
    try:
        # Entire request holds the high-priority gate: builds cannot interleave.
        with scheduler.acquire("high"):
            q_kwargs = _build_kwargs(request.query, rerank=True)
            doc_kwargs = [_build_kwargs(doc, rerank=True) for doc in request.documents]
            if request.fast:
                deferred = [
                    i for i, kwargs in enumerate(doc_kwargs)
                    if not _is_cached(kwargs, request.dimension)
                ]
                if deferred:
                    return {
                        "status": "deferred",
                        "scores": [],
                        "deferred": deferred,
                        "backend": "WeMM-Embedding-Omni-3B",
                        "native_media": True,
                    }
            q_vec = _encode(q_kwargs, request.dimension, take_gate=False)[None, :]
            doc_vecs = [
                _encode(kwargs, request.dimension, take_gate=False) for kwargs in doc_kwargs
            ]
            docs = torch.stack(doc_vecs)
            scores = (docs @ q_vec.T).squeeze(-1)
            if request.apply_logit_scale:
                scores = scores * LOGIT_SCALE
            return {
                "scores": scores.tolist(),
                "dimension": request.dimension,
                "backend": "WeMM-Embedding-Omni-3B",
                "logit_scale": LOGIT_SCALE,
                "native_media": True,
            }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"score failed: {exc}") from exc


@app.post("/warmup")
def warmup(request: WarmupRequest) -> Dict[str, Any]:
    """Pre-encode native media of every chunk so reranking hits the cache."""
    # Only uncached documents need a forward pass (persistent cache makes
    # restarts effectively free).
    pending = []
    skipped_video = 0
    for doc in request.documents:
        kwargs = _build_kwargs(doc, rerank=True)
        if not request.allow_video and kwargs.get("video"):
            skipped_video += 1
            continue
        if not _is_cached(kwargs, request.dimension):
            pending.append(doc)
    skipped = len(request.documents) - len(pending) - skipped_video
    documents = list(pending)

    # Claim the running state synchronously before spawning the worker so
    # concurrent /warmup calls cannot start two workers.
    with _warmup_lock:
        if _warmup_state["running"]:
            return {"status": "running", **_warmup_state}
        _warmup_state.update(
            running=True, total=len(documents), done=0, cancel=False
        )

    def worker() -> None:
        started = time.time()
        for doc in documents:
            with _warmup_lock:
                cancelled = bool(_warmup_state["cancel"])
            if cancelled:
                print("[warmup] cancelled", flush=True)
                break
            try:
                _encode(_build_kwargs(doc, rerank=True), request.dimension, priority="low")
            except Exception as exc:
                print(f"[WARN] warmup failed for {doc}: {exc}", flush=True)
            with _warmup_lock:
                _warmup_state["done"] += 1
        with _warmup_lock:
            _warmup_state["running"] = False
        with _cache_lock:
            cache_len = len(_vector_cache)
        print(
            f"[warmup] done, cache={cache_len}, "
            f"computed={len(documents)}, skipped={skipped}, "
            f"skipped_video={skipped_video}, {time.time() - started:.1f}s",
            flush=True,
        )

    threading.Thread(target=worker, daemon=True).start()
    return {
        "status": "started",
        "documents": len(documents),
        "skipped_cached": skipped,
        "skipped_video": skipped_video,
    }


@app.post("/warmup/cancel")
def cancel_warmup() -> Dict[str, Any]:
    with _warmup_lock:
        _warmup_state["cancel"] = True
        state = dict(_warmup_state)
    return {"status": "cancel_requested", **state}


if __name__ == "__main__":
    uvicorn.run(app, host=bind_host(), port=PORT)
