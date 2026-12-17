"""HTTP client for the isolated WeMM-Embedding-Omni service."""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Dict, List, Optional

import requests
import torch

DEFAULT_URL = "http://127.0.0.1:8013"

# Throttle repeated automatic /warmup submissions from the deferred scorer.
_warm_submit_lock = threading.Lock()
_warm_submitted: Dict[str, float] = {}


class WeMMServiceEmbedder:
    """Drop-in replacement for Qwen3VLEmbedder backed by the /embed service."""

    def __init__(self, base_url: str | None = None, dimension: int = 2048,
                 priority: str | None = None, instruction: str | None = None,
                 query_instruction: str | None = None):
        self.base_url = (base_url or os.environ.get("VRAG_WEMM_URL", DEFAULT_URL)).rstrip("/")
        self.dimension = dimension
        # Query embeddings are high priority by default; index builds set
        # VRAG_WEMM_PRIORITY=low so they yield to live search traffic.
        self.priority = priority or os.environ.get("VRAG_WEMM_PRIORITY", "high")
        self.device = torch.device("cpu")  # vectors are returned as CPU tensors
        # Official WeMM supports a task-specific instruction as a protected
        # prefix. Empty by default -> byte-for-byte the baseline behaviour.
        self.instruction = instruction if instruction is not None else os.environ.get(
            "VRAG_DOC_INSTRUCTION", "")
        self.query_instruction = (
            query_instruction if query_instruction is not None
            else os.environ.get("VRAG_QUERY_INSTRUCTION", self.instruction)
        )

    @torch.no_grad()
    def process(self, inputs: List[Dict[str, Any]], normalize: bool = True,
                query: bool = False) -> torch.Tensor:
        instruction = self.query_instruction if query else self.instruction
        items = []
        for entry in inputs:
            item: Dict[str, Any] = {}
            if entry.get("text"):
                item["text"] = entry["text"]
            if entry.get("image"):
                item["image"] = entry["image"]
            if entry.get("audio"):
                item["audio"] = entry["audio"]
            if entry.get("video"):
                item["video"] = entry["video"]
                # The whole point of WeMM: read the soundtrack with the frames.
                item["use_audio_in_video"] = bool(entry.get("use_audio_in_video", True))
            if not item:
                raise ValueError(f"Empty WeMM embedding item: {entry}")
            if instruction:
                item["instruction"] = instruction
            items.append(item)

        try:
            response = requests.post(
                self.base_url + "/embed",
                json={"items": items, "dimension": self.dimension, "priority": self.priority},
                timeout=600,
            )
            response.raise_for_status()
            vectors = response.json()["embeddings"]
        except Exception as exc:
            raise RuntimeError(
                f"WeMM embedding service unavailable at {self.base_url}: {exc}"
            ) from exc

        tensor = torch.tensor(vectors, dtype=torch.float32)
        if normalize:
            tensor = torch.nn.functional.normalize(tensor, p=2, dim=-1)
        return tensor


class WeMMServiceScorer:
    """Native omnimodal reranker backed by the /score service.

    Unlike a text cross-encoder, every candidate is scored from its original
    media (image pixels, audio waveform, video frames + soundtrack) in the
    same WeMM vector space as the query.
    """

    def __init__(self, base_url: str | None = None, dimension: int = 2048,
                 apply_logit_scale: bool = False, fast: bool | None = None,
                 instruction: str | None = None, query_instruction: str | None = None):
        self.base_url = (base_url or os.environ.get("VRAG_WEMM_URL", DEFAULT_URL)).rstrip("/")
        self.dimension = dimension
        self.apply_logit_scale = apply_logit_scale
        self.fast = fast if fast is not None else os.environ.get("VRAG_RERANK_FAST", "1") == "1"
        self.instruction = instruction if instruction is not None else os.environ.get(
            "VRAG_DOC_INSTRUCTION", "")
        self.query_instruction = (
            query_instruction if query_instruction is not None
            else os.environ.get("VRAG_QUERY_INSTRUCTION", self.instruction)
        )

    def _defer_warmup(self, documents: List[Dict[str, Any]], indices: List[int]) -> None:
        """Queue uncached native media for low-priority background encoding.

        Only cheap (text/image/audio) items are warmed automatically. A video
        forward pass can hold the single inference gate for minutes and starve
        live queries, so server-side ``/warmup`` skips videos unless
        ``VRAG_SCORE_WARM_VIDEO=1`` is explicitly set (do that only with no
        query traffic). Repeated identical submissions are throttled too.
        """
        missing = [documents[i] for i in indices if 0 <= i < len(documents)]
        if not missing:
            return
        if os.environ.get("VRAG_SCORE_DEFER_WARMUP", "1") != "1":
            return
        key = repr(sorted(str((d.get("video"), d.get("image"), d.get("audio"),
                               d.get("text"), d.get("instruction"))) for d in missing))
        now = time.time()
        with _warm_submit_lock:
            if key in _warm_submitted and now - _warm_submitted[key] < 300:
                return
            _warm_submitted[key] = now

        def worker() -> None:
            try:
                requests.post(
                    self.base_url + "/warmup",
                    json={
                        "documents": missing,
                        "dimension": self.dimension,
                        "allow_video": os.environ.get("VRAG_SCORE_WARM_VIDEO", "0") == "1",
                    },
                    timeout=30,
                )
            except Exception:
                pass

        threading.Thread(target=worker, daemon=True).start()

    def score(self, query: Dict[str, Any], documents: List[Dict[str, Any]]) -> Optional[List[float]]:
        """Return cosine scores, or None when media vectors are still warming.

        None means "keep the FAISS order": the candidate media has been queued
        for background encoding and the next identical query will be reranked
        natively. This is what decouples index builds from live query latency.
        """
        q = dict(query)
        docs = list(documents)
        if self.query_instruction:
            q["instruction"] = self.query_instruction
        if self.instruction:
            docs = [{**d, "instruction": self.instruction} for d in docs]
        try:
            response = requests.post(
                self.base_url + "/score",
                json={
                    "query": q,
                    "documents": docs,
                    "dimension": self.dimension,
                    "apply_logit_scale": self.apply_logit_scale,
                    "fast": self.fast,
                },
                timeout=900,
            )
            response.raise_for_status()
            payload = response.json()
            if payload.get("status") == "deferred":
                # Warm the *instruction-decorated* documents, otherwise the
                # background job would cache vectors under the wrong cache key.
                self._defer_warmup(docs, payload.get("deferred", []))
                return None
            return [float(x) for x in payload["scores"]]
        except Exception as exc:
            raise RuntimeError(
                f"WeMM scoring service unavailable at {self.base_url}: {exc}"
            ) from exc
