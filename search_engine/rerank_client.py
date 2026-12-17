"""HTTP client for the Qwen3-VL-Reranker-2B cross-encoder service (8015)."""
import os
from typing import Any, Dict, List, Optional

import requests

DEFAULT_URL = "http://127.0.0.1:8015"


class CrossEncoderScorer:
    """Relevance scorer; returns None when the cache is still warming (fast mode)."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        fast: bool = True,
        timeout: int = 900,
    ) -> None:
        self.base_url = (base_url or os.environ.get("VRAG_CE_URL", DEFAULT_URL)).rstrip("/")
        self.fast = fast
        self.timeout = timeout

    def score(self, query: str, documents: List[str]) -> Optional[List[float]]:
        try:
            response = requests.post(
                self.base_url + "/score",
                json={"query": query, "documents": documents, "fast": self.fast},
                timeout=self.timeout,
            )
            response.raise_for_status()
            payload = response.json()
            scores = payload.get("scores")
            if scores is None:
                return None
            return [float(x) for x in scores]
        except Exception as exc:
            print(f"[WARN] Cross-encoder service unavailable at {self.base_url}: {exc}")
            return None

    def health(self) -> Dict[str, Any]:
        try:
            return requests.get(self.base_url + "/health", timeout=10).json()
        except Exception:
            return {}
