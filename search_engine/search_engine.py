"""Multimodal retrieval engine for VRAG.

Supports text / image / video retrieval with Qwen3-VL-Embedding (recommended),
GVE and bge-m3. The index is a FAISS inner-product index over L2-normalized
vectors, so inner product == cosine similarity.

Video retrieval fixes (Dec 2026):
  * media paths are normalized to absolute paths; qwen-vl-utils' torchcodec
    backend does not understand ``file://`` URLs;
  * decoding errors are no longer silently converted to a "NULL" text vector;
  * video batches are isolated so one bad clip cannot corrupt the index;
  * file paths in stored metadata are resolved against the project root,
    making the index portable across working directories.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union
from urllib.parse import quote

import faiss
import numpy as np
import torch
from tqdm import tqdm

SEARCH_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SEARCH_DIR.parent
# Project root must precede SEARCH_DIR: search_engine/ is a package, while
# SEARCH_DIR contains a search_engine.py module that would shadow it.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SEARCH_DIR) not in sys.path:
    sys.path.append(str(SEARCH_DIR))

from search_engine.config import (  # noqa: E402
    index_file_paths,
    resolve_model_stem,
    wemm_native_document,
    write_jsonl_atomic,
    write_text_atomic,
)

TEXT_SUFFIXES = {".txt", ".md", ".json"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

WEMM_DIMENSIONS = {
    "0.9B": 1024, "3B": 2048, "5B": 2560, "9B": 4096, "35B-A3B": 2048,
}


def resolve_model_path(name_or_path: Union[str, Path]) -> str:
    """Resolve a model name/path to an absolute local path."""
    candidates = [
        Path(name_or_path),
        SEARCH_DIR / str(name_or_path),
        PROJECT_ROOT / str(name_or_path),
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate.resolve())
    return str(name_or_path)  # let transformers/HF resolve model ids


def resolve_media_path(path: str) -> str:
    """Resolve a stored media path to an absolute, forward-slash path."""
    if not isinstance(path, str) or path.startswith(("http://", "https://", "data:")):
        return path
    candidate = Path(path.replace("\\", "/"))
    if candidate.is_absolute():
        return candidate.as_posix()
    for base in (PROJECT_ROOT, SEARCH_DIR, Path.cwd()):
        if (base / candidate).exists():
            return (base / candidate).resolve().as_posix()
    return str(candidate.resolve())


def normalize_entry(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Return an entry with absolute paths and source/location metadata.

    Legacy image/video index rows only had ``type`` and ``file_path``; derive
    source metadata on the fly so every hit has a name, location and link.
    """
    item = dict(entry)
    if item.get("file_path"):
        item["file_path"] = resolve_media_path(item["file_path"])
    if not item.get("source_name") and item.get("file_path"):
        path = Path(item["file_path"])
        item["source_name"] = path.name
        try:
            rel = path.relative_to(PROJECT_ROOT).as_posix()
            item["source_uri"] = "/media/" + quote(rel)
        except ValueError:
            item["source_uri"] = item["file_path"]
        item.setdefault("location", {})
        item.setdefault("preview", path.name)
        item.setdefault("content", "")
    return item


class SearchEngine:
    def __init__(
        self,
        embed_model_name: str = "Qwen3-VL-Embedding-2B",
        device: Optional[str] = None,
        reranker_model_path: Optional[str] = None,
    ):
        self.embed_model_name = embed_model_name
        self.embed_model_name_file = resolve_model_stem(embed_model_name)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = resolve_model_path(embed_model_name)

        if "GVE" in embed_model_name:
            from models.GVE import AutoModelForSentenceEmbeddingTriplet, VLProcessor

            model_name_or_path = "Alibaba-NLP/GVE-7B" if "7B" in embed_model_name else "Alibaba-NLP/GVE-3B"
            self.dimension = 3584 if "7B" in embed_model_name else 2048
            self.model = AutoModelForSentenceEmbeddingTriplet(model_name_or_path)
            self.processor = VLProcessor(model_name_or_path)
        elif "bge-m3" in embed_model_name:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(embed_model_name, device=self.device)
            self.dimension = self.model.get_sentence_embedding_dimension()
        elif "WeMM" in embed_model_name:
            from search_engine.wemm_client import WeMMServiceEmbedder

            self.dimension = next(
                (dim for tag, dim in WEMM_DIMENSIONS.items() if tag in embed_model_name), 2048
            )
            self.model = WeMMServiceEmbedder(
                base_url=os.environ.get("VRAG_WEMM_URL", "http://127.0.0.1:8013"),
                dimension=self.dimension,
            )
        elif "Qwen3-VL" in embed_model_name or "Qwen3_VL" in embed_model_name:
            from models.Qwen3_VL_Embedding.qwen3_vl_embedding import Qwen3VLEmbedder

            config_path = Path(self.model_path) / "config.json"
            if config_path.exists():
                with open(config_path, "r", encoding="utf-8") as fh:
                    config = json.load(fh)
                self.dimension = int(config["text_config"]["hidden_size"])
            else:
                self.dimension = 4096 if "8B" in embed_model_name else 2048

            # Qwen3VLEmbedder picks CUDA automatically; force CPU when requested.
            old_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
            if self.device == "cpu":
                os.environ["CUDA_VISIBLE_DEVICES"] = ""
            try:
                self.model = Qwen3VLEmbedder(self.model_path)
            finally:
                if old_visible is None:
                    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                else:
                    os.environ["CUDA_VISIBLE_DEVICES"] = old_visible
        else:
            raise ValueError(f"Unsupported embedding model: {embed_model_name}")

        self.index: Optional[faiss.Index] = None
        self.file_data_list: List[Dict[str, Any]] = []
        self.meta_data: Optional[Dict[str, Any]] = None

        # Optional second stage reranking.
        #   wemm    -> native omnimodal cosine scoring over original media
        #              (official WeMM recipe: similarity(query, document))
        #   qwen3vl -> Qwen3-VL-Reranker-2B cross-encoder (legacy / non-WeMM)
        #   none    -> pure embedding retrieval
        self.reranker = None
        default_reranker = PROJECT_ROOT / "Qwen3-VL-Reranker-2B"
        self.reranker_path = (
            reranker_model_path
            or os.environ.get("VRAG_RERANKER_PATH")
            or (str(default_reranker) if default_reranker.exists() else None)
        )
        default_backend = "wemm" if "WeMM" in embed_model_name else ("qwen3vl" if self.reranker_path else "none")
        self.rerank_backend = os.environ.get("VRAG_RERANK_BACKEND", default_backend).lower()
        self.wemm_scorer = None
        self.reranker_top_k = int(os.environ.get("VRAG_RERANKER_CANDIDATES", "10"))
        if self.rerank_backend == "wemm":
            from search_engine.wemm_client import WeMMServiceScorer

            self.wemm_scorer = WeMMServiceScorer(
                base_url=os.environ.get("VRAG_WEMM_URL", "http://127.0.0.1:8013"),
                dimension=self.dimension,
                apply_logit_scale=os.environ.get("VRAG_RERANK_LOGIT_SCALE", "0") == "1",
            )

        # --- Hybrid recall + calibration + relevance gate (2026 best practice) ---
        # BM25 + dense -> RRF(k=60); hubness de-centring; calibrated refusal.
        # Every layer can be switched off to restore the previous behaviour.
        self.hybrid_enabled = os.environ.get("VRAG_HYBRID", "1") == "1"
        self.rrf_k = int(os.environ.get("VRAG_RRF_K", "60"))
        self.retrieve_top = int(os.environ.get("VRAG_RETRIEVE_TOP", "25"))
        self.bm25_min_score = float(os.environ.get("VRAG_BM25_MIN_SCORE", "2.0"))
        self.bm25_rel_cut = float(os.environ.get("VRAG_BM25_REL_CUT", "0.35"))
        self.hub_penalty = float(os.environ.get("VRAG_HUB_PENALTY", "0.15"))
        self.gate_enabled = os.environ.get("VRAG_RELEVANCE_GATE", "1") == "1"
        # Calibrated on a labelled set (16 answerable / 12 off-topic questions):
        # 0.49 refuses all 7 "nearest neighbour padding" queries while keeping
        # 13/16 answerable ones. Recalibrate if the model or corpus changes.
        self.min_score = float(os.environ.get("VRAG_MIN_SCORE", "0.49"))
        self.min_margin = float(os.environ.get("VRAG_MIN_MARGIN", "0.0"))
        self.sparse = None          # CharBM25 instance
        self._vectors = None        # (n, dim) matrix, equivalent to IndexFlatIP
        self.hub_scores = None      # cosine of each doc with the corpus centre

        # --- Stage 3: cross-encoder relevance gate (Qwen3-VL-Reranker-2B) ---
        # A dual-tower cosine cannot tell "semantically similar" from "actually
        # answers the query". The cross-encoder does query-document interaction
        # and returns a calibrated yes/no probability used for the final
        # ordering and the refusal decision. Fast mode means a cold cache never
        # blocks a query: it transparently falls back to stage 2.
        self.ce_gate = os.environ.get("VRAG_CE_GATE", "1") == "1"
        self.ce_top_n = int(os.environ.get("VRAG_CE_TOP_N", "5"))
        # Calibrated on 16 answerable / 12 off-topic questions: 0.48 keeps
        # 14/16 answerable while refusing 10/12 off-topic (all 7 "padding"
        # queries included). Cosine floor 0.49 keeps 13/16.
        self.ce_min_score = float(os.environ.get("VRAG_CE_MIN_SCORE", "0.48"))
        self.ce_scorer = None
        if self.ce_gate:
            try:
                from search_engine.rerank_client import CrossEncoderScorer

                self.ce_scorer = CrossEncoderScorer(
                    fast=os.environ.get("VRAG_CE_FAST", "1") == "1"
                )
            except Exception as exc:
                print(f"[WARN] Cross-encoder gate unavailable: {exc}")

    @property
    def rerank_enabled(self) -> bool:
        return self.rerank_backend == "wemm" or (self.rerank_backend == "qwen3vl" and bool(self.reranker_path))

    # ------------------------------------------------------------------
    # Index persistence
    # ------------------------------------------------------------------
    def _index_names(self, input_dir: Union[str, Path]) -> tuple[Path, Path, Path]:
        return index_file_paths(input_dir, self.embed_model_name)

    def load_index(self, input_dir: Union[str, Path]) -> None:
        index_path, data_path, meta_path = self._index_names(input_dir)
        for path in (index_path, data_path, meta_path):
            if not path.exists():
                raise FileNotFoundError(f"Index file missing: {path}")

        with open(meta_path, "r", encoding="utf-8") as fh:
            self.meta_data = json.load(fh)
        if self.meta_data["model_name"] != self.embed_model_name:
            raise ValueError(
                f"Index was built with {self.meta_data['model_name']}, "
                f"but current model is {self.embed_model_name}"
            )
        self.index = faiss.read_index(str(index_path))
        with open(data_path, "r", encoding="utf-8") as fh:
            self.file_data_list = [normalize_entry(json.loads(line)) for line in fh if line.strip()]

        if self.meta_data["num_vectors"] != self.index.ntotal or len(self.file_data_list) != self.index.ntotal:
            raise ValueError(
                f"Index inconsistency: meta={self.meta_data['num_vectors']}, "
                f"faiss={self.index.ntotal}, metadata rows={len(self.file_data_list)}"
            )
        if self.index.d != self.dimension:
            raise ValueError(f"Index dim {self.index.d} != model dim {self.dimension}")
        print(
            f"Loaded index from {input_dir}: {self.index.ntotal} vectors "
            f"({self.embed_model_name}, dim={self.index.d})"
        )
        self._setup_retrieval()

    def load_multi_index_corpus_together(self, input_dir_list: Sequence[Union[str, Path]]) -> None:
        """Load and merge several indices (image / video / text)."""
        combined_index = None
        combined_data: List[Dict[str, Any]] = []
        for input_dir in input_dir_list:
            index_path, data_path, meta_path = self._index_names(input_dir)
            if not index_path.exists():
                print(f"[WARN] Skipping missing index: {index_path}")
                continue
            with open(meta_path, "r", encoding="utf-8") as fh:
                meta = json.load(fh)
            if meta["model_name"] != self.embed_model_name:
                raise ValueError(f"Model mismatch in {input_dir}: {meta['model_name']}")
            if meta["vector_dimension"] != self.dimension:
                raise ValueError(f"Dimension mismatch in {input_dir}: {meta['vector_dimension']}")
            with open(data_path, "r", encoding="utf-8") as fh:
                data = [normalize_entry(json.loads(line)) for line in fh if line.strip()]
            current = faiss.read_index(str(index_path))
            num_vectors = current.ntotal  # merge_from() empties the source index
            if num_vectors != len(data):
                raise ValueError(f"Row/vector mismatch in {input_dir}: {len(data)} vs {num_vectors}")

            if combined_index is None:
                combined_index = current
                combined_data = data
            else:
                combined_index.merge_from(current)
                combined_data.extend(data)
            print(f"  + {input_dir}: {num_vectors} vectors")

        if combined_index is None:
            raise FileNotFoundError(f"No usable index found in {list(input_dir_list)}")
        self.index = combined_index
        self.file_data_list = combined_data
        self.meta_data = {
            "model_name": self.embed_model_name,
            "num_vectors": combined_index.ntotal,
            "vector_dimension": self.dimension,
        }
        print(f"Merged index ready: {combined_index.ntotal} vectors")
        self._setup_retrieval()

    def _setup_retrieval(self) -> None:
        """Build the lexical leg and hubness statistics for the loaded index."""
        if self.index is None or not self.file_data_list:
            self._vectors = None
            self.hub_scores = None
            self.sparse = None
            return
        n = self.index.ntotal
        try:
            # IndexFlatIP over L2-normalized vectors. Prefer a batched native
            # reconstruct over a Python loop (much faster for larger corpora).
            try:
                self._vectors = np.asarray(
                    self.index.reconstruct_n(0, n), dtype="float32"
                )
            except Exception:
                self._vectors = np.stack(
                    [self.index.reconstruct(i) for i in range(n)]
                ).astype("float32")
            if self._vectors.ndim != 2:
                self._vectors = self._vectors.reshape(n, -1)
            centre = self._vectors.mean(axis=0)
            norm = float(np.linalg.norm(centre)) or 1.0
            self.hub_scores = (self._vectors @ (centre / norm)).astype("float32")
        except Exception as exc:
            print(f"[WARN] Hubness calibration unavailable: {exc}")
            self._vectors = None
            self.hub_scores = None
        # Build the lexical index regardless of the server default so the
        # per-request ``hybrid`` toggle can enable it without a reload.
        try:
            from search_engine.sparse_index import CharBM25

            self.sparse = CharBM25.from_entries(self.file_data_list)
            print(f"Hybrid retrieval ready: BM25 over {n} chunks (RRF k={self.rrf_k})")
        except Exception as exc:
            print(f"[WARN] BM25 leg unavailable: {exc}")
            self.sparse = None

    def _hybrid_candidates(
        self, query: str, qv: np.ndarray, cfg: Dict[str, Any]
    ) -> List[Tuple[int, float]]:
        """Return (index, raw cosine) candidate list, best-first.

        Dense scores are de-centred by the corpus hubness before ranking, then
        fused with the BM25 ranks via reciprocal rank fusion. RRF operates on
        ranks only, so the two score scales need no calibration.
        """
        retrieve_top = max(int(cfg["retrieve_top"]), 1)
        reranker_top_k = max(int(cfg["reranker_top_k"]), 1)
        if self._vectors is None:
            # Fallback to plain FAISS search if calibration is unavailable.
            fetch = min(max(retrieve_top, reranker_top_k), self.index.ntotal)
            sims, ids = self.index.search(qv[None, :].astype("float32"), fetch)
            return [(int(i), float(s)) for i, s in zip(ids[0], sims[0]) if i >= 0]

        raw = (self._vectors @ qv.astype("float32")).astype("float32")
        calibrated = raw.copy()
        hub_penalty = float(cfg["hub_penalty"])
        if hub_penalty > 0 and self.hub_scores is not None:
            calibrated = calibrated - hub_penalty * self.hub_scores
        dense_order = np.argsort(-calibrated)[:retrieve_top].tolist()

        sparse_hits: List[Tuple[int, float]] = []
        if cfg["hybrid_enabled"] and self.sparse is not None:
            hits = self.sparse.search(query, retrieve_top)
            if hits:
                # Only let significant lexical evidence into the fusion; weak
                # bigram coincidences would otherwise inject noise.
                cut = max(
                    float(cfg["bm25_min_score"]),
                    hits[0][1] * float(cfg["bm25_rel_cut"]),
                )
                sparse_hits = [(i, s) for i, s in hits if s >= cut]

        if not sparse_hits:
            fused = dense_order
        else:
            rrf_k = max(int(cfg["rrf_k"]), 1)
            fused_scores: Dict[int, float] = {}
            for ranked in (dense_order, [i for i, _ in sparse_hits]):
                for rank, idx in enumerate(ranked, start=1):
                    fused_scores[idx] = fused_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)
            # Stable tie-break: RRF score first, then calibrated dense score.
            fused = sorted(
                fused_scores,
                key=lambda i: (fused_scores[i], float(calibrated[i])),
                reverse=True,
            )

        pool = max(reranker_top_k, 1)
        return [(int(i), float(raw[i])) for i in fused[:pool]]

    def _passes_gate(
        self, row: List[Dict[str, Any]], cfg: Optional[Dict[str, Any]] = None
    ) -> bool:
        """Calibrated relevance floor; rejects 'nearest neighbour' padding."""
        if not row:
            return False
        # Row order can be hybrid/RRF order when reranking is disabled, so
        # compute the two highest scores instead of assuming row[0] is max.
        scores = sorted((float(item["score"]) for item in row), reverse=True)
        top = scores[0]
        second = scores[1] if len(scores) > 1 else 0.0
        floor = float(cfg["min_score"] if cfg is not None else self.min_score)
        min_margin = float(cfg["min_margin"] if cfg is not None else self.min_margin)
        return top >= floor and (top - second) >= min_margin

    def _save_index_and_metadata(
        self,
        index: faiss.Index,
        file_data_list: List[Dict[str, Any]],
        index_path: Path,
        file_data_list_path: Path,
        meta_data_path: Path,
    ) -> None:
        # Write all three files via temp + os.replace so a concurrent reload
        # never observes a half-written FAISS index / metadata pair.
        tmp_index = index_path.with_name(index_path.name + f".{os.getpid()}.tmp")
        faiss.write_index(index, str(tmp_index))
        os.replace(tmp_index, index_path)
        write_jsonl_atomic(file_data_list_path, file_data_list)
        write_text_atomic(
            meta_data_path,
            json.dumps(
                {
                    "vector_dimension": index.d,
                    "num_vectors": index.ntotal,
                    "model_name": self.embed_model_name,
                    "date_created": time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime()),
                },
                indent=2,
                ensure_ascii=False,
            ),
        )

    # ------------------------------------------------------------------
    # Index building
    # ------------------------------------------------------------------
    @staticmethod
    def _infer_type(path: Union[str, Path]) -> Optional[str]:
        suffix = Path(path).suffix.lower()
        if suffix in TEXT_SUFFIXES:
            return "text"
        if suffix in IMAGE_SUFFIXES:
            return "image"
        if suffix in VIDEO_SUFFIXES:
            return "video"
        return None

    def build_index(
        self,
        input_dir: Union[str, Path],
        index_output_path: Union[str, Path],
        corpus_output_path: Optional[Union[str, Path]] = None,
        bs: int = 2,
        save_interval: int = 256,
        fps: float = 1.0,
        max_frames: int = 8,
        modality: Optional[str] = None,
        force: bool = False,
        progress_callback: Optional[Any] = None,
        should_cancel: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Build or incrementally update an index from a directory/jsonl file.

        Returns stats: {"new": n, "indexed": n, "failed": n, "total": n}.
        """
        index_output_path = Path(index_output_path)
        corpus_output_path = Path(corpus_output_path or index_output_path)
        index_output_path.mkdir(parents=True, exist_ok=True)
        corpus_output_path.mkdir(parents=True, exist_ok=True)
        index_path, data_path, meta_path = self._index_names(index_output_path)
        corpus_data_path = corpus_output_path / data_path.name

        if not force and all(p.exists() for p in (index_path, meta_path, corpus_data_path)):
            self.load_index(index_output_path)
        else:
            self.index = faiss.IndexFlatIP(self.dimension)
            self.file_data_list = []

        # Collect new corpus entries
        new_entries: List[Dict[str, Any]] = []
        source = Path(input_dir)
        source_is_jsonl = source.is_file() and source.suffix.lower() == ".jsonl"
        if source_is_jsonl:
            with open(source, "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        new_entries.append(normalize_entry(json.loads(line)))
        elif source.is_dir():
            for file_path in sorted(source.iterdir()):
                if file_path.name.startswith(".") or not file_path.is_file():
                    continue
                item_type = self._infer_type(file_path)
                if item_type is None or (modality and item_type != modality):
                    continue
                entry: Dict[str, Any] = {
                    "type": item_type,
                    "file_path": resolve_media_path(str(file_path)),
                }
                if item_type == "text":
                    entry["content"] = file_path.read_text(encoding="utf-8", errors="replace")
                new_entries.append(normalize_entry(entry))
        else:
            raise FileNotFoundError(f"Input corpus not found: {source}")

        # Prefer stable chunk uid over file_path: re-chunking may point to a
        # resized embedding copy while the source file stays unchanged.
        def dedup_key(entry: Dict[str, Any]) -> Any:
            return entry.get("uid") or entry.get("file_path") or entry.get("content")

        pruned = 0
        if source_is_jsonl:
            # chunks.jsonl is the authoritative snapshot for a chunk corpus.
            # Drop vectors whose chunk no longer exists (file modified/deleted
            # or re-chunked) so the FAISS index does not accumulate stale rows.
            valid_keys = {dedup_key(entry) for entry in new_entries}
            keep_indices: List[int] = []
            keep_entries: List[Dict[str, Any]] = []
            seen_keep: set = set()
            for i, entry in enumerate(self.file_data_list):
                key = dedup_key(entry)
                if key in valid_keys and key not in seen_keep:
                    seen_keep.add(key)
                    keep_indices.append(i)
                    keep_entries.append(entry)
            if len(keep_indices) != len(self.file_data_list):
                if keep_indices:
                    try:
                        all_vecs = np.asarray(
                            self.index.reconstruct_n(0, self.index.ntotal),
                            dtype="float32",
                        )
                        kept_vecs = all_vecs[keep_indices]
                    except Exception:
                        kept_vecs = np.vstack(
                            [self.index.reconstruct(i) for i in keep_indices]
                        ).astype("float32")
                else:
                    kept_vecs = None
                new_index = faiss.IndexFlatIP(self.dimension)
                if kept_vecs is not None:
                    new_index.add(kept_vecs.astype("float32"))
                pruned = len(self.file_data_list) - len(keep_indices)
                print(f"Pruned {pruned} stale vector(s) not present in {source.name}")
                self.index = new_index
                self.file_data_list = keep_entries

        seen = {dedup_key(entry) for entry in self.file_data_list}
        pending = [entry for entry in new_entries if dedup_key(entry) not in seen]
        if not pending:
            if pruned:
                self._save_index_and_metadata(
                    self.index, self.file_data_list, index_path, corpus_data_path, meta_path
                )
                self._setup_retrieval()
            print("Index already up to date; nothing to do.")
            return {"new": 0, "indexed": 0, "failed": 0, "total": self.index.ntotal}

        print(f"Encoding {len(pending)} new item(s) with {self.embed_model_name} ...")
        indexed = failed = 0
        last_saved = 0

        def add_entries(entries: List[Dict[str, Any]], vectors: np.ndarray) -> None:
            nonlocal indexed
            self.index.add(vectors.astype(np.float32))
            self.file_data_list.extend(entries)
            indexed += len(entries)

        for start in tqdm(range(0, len(pending), bs)):
            if should_cancel is not None and should_cancel():
                print("[build] cancellation requested, keeping encoded chunks")
                break
            batch = pending[start:start + bs]
            try:
                vectors = self._encode_documents(batch, fps=fps, max_frames=max_frames)
                add_entries(batch, vectors)
            except Exception as exc:
                if len(batch) == 1:
                    failed += 1
                    print(f"[WARN] Skipped item starting at {start}: {exc}")
                else:
                    # Isolate a bad media file: retry one-by-one so a single
                    # corrupt file cannot drop the whole batch.
                    print(f"[WARN] Batch starting at {start} failed ({exc}); retrying items individually")
                    for entry in batch:
                        if should_cancel is not None and should_cancel():
                            break
                        try:
                            vectors = self._encode_documents([entry], fps=fps, max_frames=max_frames)
                            add_entries([entry], vectors)
                        except Exception as item_exc:
                            failed += 1
                            label = entry.get("source_name") or entry.get("file_path") or "?"
                            print(f"[WARN] Skipped {label}: {item_exc}")

            if progress_callback is not None:
                progress_callback(indexed, len(pending), failed)
            if indexed - last_saved >= save_interval:
                self._save_index_and_metadata(
                    self.index, self.file_data_list, index_path, corpus_data_path, meta_path
                )
                last_saved = indexed

        self._save_index_and_metadata(
            self.index, self.file_data_list, index_path, corpus_data_path, meta_path
        )
        self._setup_retrieval()
        print(f"Index saved: {index_path} ({self.index.ntotal} vectors, {failed} failures)")
        return {
            "new": len(pending),
            "indexed": indexed,
            "failed": failed,
            "total": self.index.ntotal,
        }

    def _encode_documents(
        self, batch: List[Dict[str, Any]], fps: float, max_frames: int
    ) -> np.ndarray:
        """Encode a batch of corpus entries to an (n, dim) float array."""
        if "WeMM" in self.embed_model_name:
            # Native omnimodal encoding: audio waveform and video soundtrack
            # are encoded directly instead of being replaced by ASR text.
            inputs = []
            for entry in batch:
                item_type = entry["type"]
                item: Dict[str, Any] = {}
                if item_type in ("text", "table"):
                    item["text"] = entry.get("content", "")
                elif item_type == "audio":
                    item["audio"] = entry.get("file_path") or entry.get("source_path")
                    if entry.get("transcript"):
                        item["text"] = entry["transcript"]
                elif item_type == "image":
                    item["image"] = entry["file_path"]
                elif item_type == "video":
                    item["video"] = entry["file_path"]
                    item["use_audio_in_video"] = True
                    if entry.get("transcript"):
                        item["text"] = entry["transcript"]
                else:
                    item["text"] = entry.get("content", entry.get("preview", ""))
                inputs.append(item)
            embeddings = self.model.process(inputs, normalize=True)
            return embeddings.detach().cpu().float().numpy()

        if "Qwen3-VL" in self.embed_model_name or "Qwen3_VL" in self.embed_model_name:
            inputs = []
            for entry in batch:
                entry_type = entry["type"]
                # Audio chunks carry ASR transcripts; tables are encoded as text.
                if entry_type in ("text", "table", "audio"):
                    inputs.append({"text": entry.get("content", "")})
                elif entry_type == "image":
                    inputs.append({"image": entry["file_path"]})
                elif entry_type == "video":
                    item: Dict[str, Any] = {
                        "video": entry["file_path"], "fps": fps, "max_frames": max_frames
                    }
                    # Mix in ASR transcript when available (official Qwen3-VL
                    # embedding supports arbitrary mixed-modal inputs).
                    if entry.get("transcript"):
                        item["text"] = entry["transcript"]
                    inputs.append(item)
                else:
                    inputs.append({"text": entry.get("content", entry.get("preview", ""))})
            embeddings = self.model.process(inputs, normalize=True)
            return embeddings.detach().cpu().float().numpy()

        if "GVE" in self.embed_model_name:
            messages = []
            for entry in batch:
                payload: Dict[str, Any] = {"type": entry["type"]}
                payload[entry["type"]] = (
                    entry.get("content", "") if entry["type"] == "text" else entry["file_path"]
                )
                if entry["type"] == "video":
                    payload.update(fps=fps, max_frames=max_frames, min_frames=8)
                messages.append([{"role": "user", "content": payload}])
            inputs = self.processor(messages).to(self.device)
            return self.model.encode(inputs).detach().cpu().float().numpy()

        # bge-m3: text only
        texts = [entry.get("content", entry.get("file_path", "")) for entry in batch]
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------
    def _encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        if "GVE" in self.embed_model_name:
            messages = [[{"role": "user", "content": [{"type": "text", "text": q}]}] for q in queries]
            inputs = self.processor(messages).to(self.device)
            vectors = self.model.encode(inputs)
        elif "bge-m3" in self.embed_model_name:
            vectors = self.model.encode(list(queries), normalize_embeddings=True)
        else:
            extra = {"query": True} if "WeMM" in self.embed_model_name else {}
            vectors = self.model.process([{"text": q} for q in queries], normalize=True, **extra)
        return vectors.detach().cpu().float().numpy() if hasattr(vectors, "detach") else np.asarray(vectors)

    def _ensure_reranker(self) -> None:
        if self.rerank_backend != "qwen3vl" or self.reranker is not None or not self.reranker_path:
            return
        try:
            from models.Qwen3_VL_Reranking.qwen3_vl_reranker import Qwen3VLReranker

            self.reranker = Qwen3VLReranker(resolve_model_path(self.reranker_path))
            print(f"Qwen3-VL reranker enabled: {self.reranker_path}")
        except Exception as exc:
            print(f"[WARN] Could not load reranker {self.reranker_path}: {exc}")
            self.reranker_path = None

    @staticmethod
    def _native_document(entry: Dict[str, Any]) -> Dict[str, Any]:
        """Build a WeMM document item from the chunk's native media."""
        return wemm_native_document(entry)

    @staticmethod
    def _ce_text(entry: Dict[str, Any]) -> str:
        """Textual evidence for the cross-encoder relevance judgement.

        Recall still uses native multimodal vectors; this only feeds the
        query-document interaction stage, where image chunks (bare filename)
        naturally score low instead of acting as universal neighbours.
        """
        for key in ("content", "transcript", "preview", "source_name"):
            value = entry.get(key)
            if isinstance(value, str) and value.strip():
                return value[:160]
        return str(entry.get("source_name", ""))

    def _apply_ce(
        self,
        query: str,
        row: List[Dict[str, Any]],
        k: int,
        cfg: Dict[str, Any],
    ) -> tuple[List[Dict[str, Any]], bool]:
        """Gate and prune with cross-encoder probabilities, keep stage-2 order.

        Offline A/B on the labelled set showed the cross-encoder is a much
        better *relevance judge* than a *ranker*: reordering by its probability
        drops correct-segment top1 from 14/14 to 11/14 (it prefers generic
        screenshots for visual questions). So scores are only used to decide
        "does this document answer the query", never to overwrite the native
        multimodal cosine ordering.
        """
        if not row or self.ce_scorer is None or not cfg["ce_gate"]:
            return row, False
        subset = row[: max(int(cfg["ce_top_n"]), k)]
        scores = self.ce_scorer.score(query, [self._ce_text(x["data"]) for x in subset])
        if scores is None or len(scores) != len(subset):
            for item in row:
                item["ce_backend"] = "warming, stage-2 order"
            return row, False
        ce_min_score = float(cfg["ce_min_score"])
        for item, value in zip(subset, scores):
            item["ce_score"] = float(value)
            item["ce_backend"] = "cross-encoder"
            item["rerank_backend"] = "WeMM (native media) + Qwen3-VL-Reranker-2B (relevance gate)"
        kept = [x for x in subset if x["ce_score"] >= ce_min_score]
        return kept, True

    def _rerank(self, query: str, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not candidates or not self.rerank_enabled:
            return candidates
        if self.rerank_backend == "wemm":
            documents = [self._native_document(item["data"]) for item in candidates]
            try:
                scores = self.wemm_scorer.score({"text": query}, documents)
                if scores is None:
                    # Native media vectors not cached yet (e.g. during an async
                    # build). Keep FAISS order instead of blocking the query;
                    # the scorer has queued background warmup.
                    for item in candidates:
                        item["rerank_backend"] = "WeMM-Embedding-Omni-3B (warming, FAISS order)"
                    return candidates
                for item, score in zip(candidates, scores):
                    item["rerank_score"] = float(score)
                    item["score"] = float(score)
                    item["rerank_backend"] = "WeMM-Embedding-Omni-3B (native media)"
                return sorted(candidates, key=lambda x: x["score"], reverse=True)
            except Exception as exc:
                print(f"[WARN] WeMM reranking failed, keeping embedding order: {exc}")
                return candidates

        self._ensure_reranker()
        if self.reranker is None:
            return candidates
        documents = []
        for item in candidates:
            entry = item["data"]
            doc: Dict[str, Any] = {}
            if entry["type"] in ("text", "table", "audio"):
                doc["text"] = entry.get("content", "")
            elif entry["type"] == "image":
                doc["image"] = entry["file_path"]
            else:
                doc["video"] = entry["file_path"]
            documents.append(doc)
        try:
            scores = self.reranker.process({"query": {"text": query}, "documents": documents})
            for item, score in zip(candidates, scores):
                item["rerank_score"] = float(score)
                item["score"] = float(score)
                item["rerank_backend"] = "Qwen3-VL-Reranker-2B"
            return sorted(candidates, key=lambda x: x["score"], reverse=True)
        except Exception as exc:
            print(f"[WARN] Reranking failed, keeping embedding order: {exc}")
            return candidates

    def _effective_options(self, overrides: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Merge request-scoped overrides into a per-request config snapshot.

        Options are passed explicitly instead of mutating shared engine
        attributes, so concurrent queries never serialize on a global lock
        and /health always reports the service defaults.
        """
        cfg: Dict[str, Any] = {
            "hybrid_enabled": self.hybrid_enabled,
            "retrieve_top": self.retrieve_top,
            "rrf_k": self.rrf_k,
            "bm25_min_score": self.bm25_min_score,
            "bm25_rel_cut": self.bm25_rel_cut,
            "hub_penalty": self.hub_penalty,
            "reranker_top_k": self.reranker_top_k,
            "gate_enabled": self.gate_enabled,
            "min_score": self.min_score,
            "min_margin": self.min_margin,
            "ce_gate": self.ce_gate,
            "ce_min_score": self.ce_min_score,
            "ce_top_n": self.ce_top_n,
        }
        if overrides:
            for key, value in overrides.items():
                if key in cfg and value is not None:
                    cfg[key] = value
        return cfg

    def search(self, queries: Union[str, Sequence[str]], top_k: int = 3,
               overrides: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        if self.index is None or not self.file_data_list:
            raise RuntimeError("Index is empty. Build or load an index before searching.")
        if isinstance(queries, str):
            queries = [queries]
        if not queries:
            return []

        cfg = self._effective_options(overrides)
        return self._search_locked(queries, top_k, cfg)

    def _search_locked(
        self,
        queries: Sequence[str],
        top_k: int,
        cfg: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        if cfg is None:
            cfg = self._effective_options(None)
        query_vectors = self._encode_queries(queries)
        k = max(1, min(top_k, len(self.file_data_list)))

        results = []
        for qi, query in enumerate(queries):
            candidates = self._hybrid_candidates(query, query_vectors[qi], cfg)
            row: List[Dict[str, Any]] = []
            for idx, score in candidates:
                if idx < 0 or idx >= len(self.file_data_list):
                    continue
                row.append(
                    {
                        "score": float(score),
                        "indice": int(idx),
                        "data": self.file_data_list[idx],
                    }
                )
            if self.rerank_enabled:
                row = self._rerank(query, row)
            row, used_ce = self._apply_ce(query, row, k, cfg)
            row = row[:k]
            if used_ce:
                # The cross-encoder already judged relevance; no cosine floor.
                accepted = bool(row)
                threshold = float(cfg["ce_min_score"])
            else:
                accepted = (not cfg["gate_enabled"]) or self._passes_gate(row, cfg)
                threshold = float(cfg["min_score"])
            if not accepted:
                top = max((float(item["score"]) for item in row), default=0.0)
                results.append({
                    "results": [],
                    "data": [],
                    "status": "no_match",
                    "message": "未在资料库中检索到与问题相关的内容，请换一种问法或补充关键词。",
                    "gate": {"top_score": top, "min_score": threshold,
                             "gate": "cross-encoder" if used_ce else "cosine"},
                })
            else:
                results.append({
                    "results": row,
                    "data": [item["data"] for item in row],
                    "status": "ok",
                    "gate": "cross-encoder" if used_ce else "cosine",
                })
        return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build a multimodal FAISS index")
    parser.add_argument("--model", default="Qwen3-VL-Embedding-2B")
    parser.add_argument("--input", default="search_engine/corpus/video")
    parser.add_argument("--output", default="search_engine/corpus/video_index")
    parser.add_argument("--modality", choices=["text", "image", "video"], default=None)
    parser.add_argument("--bs", type=int, default=1)
    parser.add_argument("--fps", type=float, default=1.0)
    parser.add_argument("--max-frames", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    engine = SearchEngine(args.model)
    engine.build_index(
        input_dir=args.input,
        index_output_path=args.output,
        bs=args.bs,
        fps=args.fps,
        max_frames=args.max_frames,
        modality=args.modality,
        force=args.force,
    )
