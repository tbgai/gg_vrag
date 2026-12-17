"""FastAPI service for multimodal (text / image / video) retrieval.

Start:
    python search_engine/search_engine_api.py

Test:
    curl -X POST http://localhost:8001/search \
      -H "Content-Type: application/json" \
      -d '{"queries": ["Qwen3 Max 模型发布"], "top_k": 3}'

Configuration (environment variables):
    VRAG_EMBED_MODEL     embedding model (default WeMM-Embedding-Omni-3B)
    VRAG_CORPUS_PATHS    comma-separated index dirs (default full_index)
    VRAG_WEMM_URL        WeMM embedding service (default http://localhost:8013)
    VRAG_RERANKER_PATH   optional Qwen3-VL-Reranker checkpoint (two-stage retrieval)
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
import uvicorn

SEARCH_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SEARCH_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SEARCH_DIR) not in sys.path:
    sys.path.append(str(SEARCH_DIR))

from search_engine.config import (  # noqa: E402
    CORPUS_ROOT,
    bind_host,
    resolve_under,
    split_path_list,
)
from search_engine.search_engine import SearchEngine  # noqa: E402

app = FastAPI(title="VRAG Multimodal Search", version="2.1")


def _media_roots() -> list[Path]:
    """Only corpus/upload trees are exposed; never the project root."""
    roots = [CORPUS_ROOT]
    for extra in split_path_list(os.environ.get("VRAG_MEDIA_ROOTS", "")):
        p = Path(extra)
        roots.append(p if p.is_absolute() else PROJECT_ROOT / p)
    return roots


@app.get("/media/{media_path:path}")
def serve_media(media_path: str):
    """Serve original corpus media for hyperlinks and <audio>/<video> players."""
    parts = Path(media_path).parts
    if (
        not media_path
        or Path(media_path).is_absolute()
        or media_path.startswith(("/", "\\"))
        or any(part.startswith(".") or part in ("..", "") for part in parts)
    ):
        raise HTTPException(status_code=404, detail="Not found")
    candidate = (PROJECT_ROOT / media_path).resolve()
    allowed = False
    for root in _media_roots():
        try:
            candidate.relative_to(root.resolve())
            allowed = True
            break
        except ValueError:
            continue
    if (
        candidate.name == "chunks.jsonl"
        or candidate.name.endswith(
            ("_file_data_list.jsonl", "_meta_data.json", "_faiss_index.bin")
        )
    ):
        raise HTTPException(status_code=404, detail="Not found")
    if not allowed or not candidate.is_file():
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(candidate)

model_path = os.environ.get("VRAG_EMBED_MODEL", "WeMM-Embedding-Omni-3B")
corpus_paths = [
    Path(p.strip())
    for p in os.environ.get(
        "VRAG_CORPUS_PATHS", "search_engine/corpus/full_index"
    ).split(",")
    if p.strip()
]
corpus_paths = [
    p if p.is_absolute() else PROJECT_ROOT / p for p in corpus_paths
]

print(f"Loading embedding model: {model_path}")
engine = SearchEngine(model_path)
try:
    engine.load_multi_index_corpus_together(corpus_paths)
except FileNotFoundError as exc:
    # 首次启动/清空语料后还没有索引：以空索引启动，等 /build 完成后的
    # /admin/reload 再加载。health 返回 indexed_vectors=0，search 会提示
    # "Index is empty. Build or load an index before searching."
    print(f"[WARN] no usable index yet ({exc}); starting with an empty index")
    import faiss as _faiss
    engine.index = _faiss.IndexFlatIP(engine.dimension)
    engine.file_data_list = []
    engine._setup_retrieval()
# Only guards the engine reference swap; in-flight queries keep their own
# engine object, so reloading never interrupts a live search.
_engine_lock = threading.RLock()


class SearchOptions(BaseModel):
    """Per-request overrides for retrieval knobs.

    ``None`` means "use the server's environment default". Keeping these
    request-scoped lets the UI expose live controls without restarting the
    service or mutating globals for other users.
    """

    hybrid: Optional[bool] = None
    retrieve_top: Optional[int] = Field(None, ge=1, le=10000)
    rrf_k: Optional[int] = Field(None, ge=1)
    hub_penalty: Optional[float] = Field(None, ge=0.0, le=10.0)
    bm25_min_score: Optional[float] = Field(None, ge=0.0)
    bm25_rel_cut: Optional[float] = Field(None, ge=0.0, le=1.0)
    reranker_top_k: Optional[int] = Field(None, ge=1, le=1000)
    relevance_gate: Optional[bool] = None
    min_score: Optional[float] = Field(None, ge=0.0, le=1.0)
    min_margin: Optional[float] = Field(None, ge=0.0, le=2.0)
    ce_gate: Optional[bool] = None
    ce_min_score: Optional[float] = Field(None, ge=0.0, le=1.0)
    ce_top_n: Optional[int] = Field(None, ge=1, le=100)

    def engine_overrides(self) -> Dict[str, Any]:
        raw = self.model_dump(exclude_none=True)
        alias = {"hybrid": "hybrid_enabled", "relevance_gate": "gate_enabled"}
        return {alias.get(k, k): v for k, v in raw.items()}


class SearchRequest(BaseModel):
    queries: List[str] = Field(..., max_length=64)
    top_k: int = Field(3, ge=1, le=100)
    vrag_ret: bool = False
    options: Optional[SearchOptions] = None


class ReloadRequest(BaseModel):
    corpus_paths: Optional[List[str]] = None


@app.get("/health")
def health() -> Dict[str, Any]:
    with _engine_lock:
        current = engine
    return {
        "status": "ok",
        "model": current.embed_model_name,
        "indexed_vectors": current.index.ntotal if current.index is not None else 0,
        "reranker": current.rerank_enabled,
        "rerank_backend": current.rerank_backend,
        "hybrid": current.hybrid_enabled,
        "hub_penalty": current.hub_penalty,
        "relevance_gate": current.gate_enabled,
        "min_score": current.min_score,
        "ce_gate": current.ce_gate,
        "ce_min_score": current.ce_min_score,
        "ce_top_n": current.ce_top_n,
        # Server defaults so a UI can seed its controls from the live service.
        "defaults": {
            "hybrid": current.hybrid_enabled,
            "retrieve_top": current.retrieve_top,
            "rrf_k": current.rrf_k,
            "hub_penalty": current.hub_penalty,
            "bm25_min_score": current.bm25_min_score,
            "bm25_rel_cut": current.bm25_rel_cut,
            "reranker_top_k": current.reranker_top_k,
            "relevance_gate": current.gate_enabled,
            "min_score": current.min_score,
            "min_margin": current.min_margin,
            "ce_gate": current.ce_gate,
            "ce_min_score": current.ce_min_score,
            "ce_top_n": current.ce_top_n,
        },
    }


@app.post("/admin/reload")
def reload_index(request: ReloadRequest) -> Dict[str, Any]:
    """Hot-swap the FAISS index after an async build, with zero downtime."""
    global engine, corpus_paths
    if request.corpus_paths:
        paths = []
        for raw in request.corpus_paths:
            candidate = Path(raw)
            if not candidate.is_absolute():
                candidate = PROJECT_ROOT / candidate
            try:
                paths.append(resolve_under(CORPUS_ROOT, candidate))
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
    else:
        paths = corpus_paths
    candidate = SearchEngine(model_path)
    try:
        candidate.load_multi_index_corpus_together(paths)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Reload failed, keeping old index: {exc}") from exc
    with _engine_lock:
        previous = engine.index.ntotal if engine.index is not None else 0
        engine = candidate
        corpus_paths = paths
    return {
        "status": "reloaded",
        "previous_vectors": previous,
        "indexed_vectors": candidate.index.ntotal,
        "corpus_paths": [str(p) for p in paths],
    }


@app.post("/search")
def search(request: SearchRequest) -> Any:
    if not request.queries:
        raise HTTPException(status_code=400, detail="queries must not be empty")
    with _engine_lock:
        current = engine
    try:
        overrides = request.options.engine_overrides() if request.options else None
        search_results = current.search(request.queries, request.top_k, overrides=overrides)
    except RuntimeError as exc:
        if "Index is empty" in str(exc):
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if request.vrag_ret:
        # Compact shape consumed by the VimRAG agent: one list per query.
        results_batch = []
        for result in search_results:
            media = []
            for idx, item in enumerate(result["data"]):
                if item.get("type") in ("image", "video", "audio"):
                    media.append(
                        {
                            "idx": idx,
                            "type": item["type"],
                            "file": item.get("file_path") or item.get("source_path"),
                            "source_name": item.get("source_name"),
                            "location": item.get("location", {}),
                            "hyperlink": item.get("source_uri") or item.get("source_path"),
                        }
                    )
            results_batch.append(media)
        return JSONResponse(content=results_batch)

    return {"results": search_results}


if __name__ == "__main__":
    uvicorn.run(app, host=bind_host(), port=int(os.environ.get("VRAG_API_PORT", "8001")))
