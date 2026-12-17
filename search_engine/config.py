"""Shared configuration, paths and small helpers for the VRAG services.

Centralises values that used to be duplicated across ingest.py, corpus_api.py,
index_service.py, the search engine and the warmup scripts:

  * modality -> extension mapping (was duplicated with a "must match" comment)
  * index file naming derived from the embedding model name
  * chunk -> WeMM native-media document conversion (was copied 3 times)
  * local-only defaults for bind host / CORS / path containment / atomic writes
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

SEARCH_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SEARCH_DIR.parent
CORPUS_ROOT = PROJECT_ROOT / "search_engine" / "corpus"

TEXT_EXT = {".txt", ".md", ".json"}
TABLE_EXT = {".csv", ".tsv", ".xlsx", ".xls"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac"}
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi", ".webm"}

# Single source of truth for accepted corpus modalities.
MODALITY_EXT: Dict[str, set] = {
    "text": set(TEXT_EXT),
    "table": set(TABLE_EXT),
    "image": set(IMAGE_EXT),
    "audio": set(AUDIO_EXT),
    "video": set(VIDEO_EXT),
}
EXT_MODALITY: Dict[str, str] = {
    ext: mod for mod, exts in MODALITY_EXT.items() for ext in exts
}

DEFAULT_EMBED_MODEL = os.environ.get("VRAG_EMBED_MODEL", "WeMM-Embedding-Omni-3B")
DEFAULT_WEMM_URL = os.environ.get("VRAG_WEMM_URL", "http://127.0.0.1:8013")


def env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def resolve_model_stem(model_name: str) -> str:
    """File-name stem used for index files built by ``model_name``."""
    return model_name.replace("/", "_").replace("-", "_")


def index_file_paths(
    index_dir: "os.PathLike[str] | str", model_name: str
) -> Tuple[Path, Path, Path]:
    """Return (faiss_index, file_data_list, meta_data) paths for an index dir."""
    directory = Path(index_dir)
    base = resolve_model_stem(model_name)
    return (
        directory / f"{base}_faiss_index.bin",
        directory / f"{base}_file_data_list.jsonl",
        directory / f"{base}_meta_data.json",
    )


def wemm_doc_instruction() -> str:
    """Official WeMM instruction prefix used for document-side encoding."""
    return os.environ.get("VRAG_DOC_INSTRUCTION", "")


def wemm_native_document(
    entry: Dict[str, Any], instruction: Optional[str] = None
) -> Dict[str, Any]:
    """Build a WeMM document item from a chunk record's native media.

    Mirrors the encoding-side item construction: text/table use their body,
    image/audio/video use the original (or embedding-copy) media path; video
    includes the soundtrack via ``use_audio_in_video``.
    """
    kind = entry.get("type")
    if kind in ("text", "table"):
        doc: Dict[str, Any] = {
            "text": entry.get("content")
            or entry.get("preview")
            or entry.get("source_name", "")
        }
    else:
        media = entry.get("file_path") or entry.get("source_path")
        if kind == "image":
            doc = {"image": media}
        elif kind == "audio":
            doc = {"audio": media}
        else:
            doc = {"video": media, "use_audio_in_video": True}
    if instruction:
        doc["instruction"] = instruction
    return doc


def bind_host() -> str:
    """Service bind address. Defaults to 0.0.0.0 for LAN access; set
    VRAG_HOST=127.0.0.1 for local-only operation."""
    return os.environ.get("VRAG_HOST", "0.0.0.0")


def cors_kwargs() -> Dict[str, Any]:
    """CORS configuration: localhost + private LAN origins by default.

    Override with ``VRAG_CORS_ORIGINS=http://host:port,...`` (or ``*``) when
    the management UI is served from a custom hostname/reverse proxy.
    """
    origins = os.environ.get("VRAG_CORS_ORIGINS", "").strip()
    if origins:
        return {
            "allow_origins": [o.strip() for o in origins.split(",") if o.strip()],
            "allow_methods": ["*"],
            "allow_headers": ["*"],
        }
    regex = os.environ.get("VRAG_CORS_ORIGIN_REGEX", "").strip()
    if not regex:
        # Allows any port on localhost and private LAN IPv4 ranges.
        regex = (
            r"^https?://("
            r"localhost|127\.0\.0\.1|"
            r"10\.\d+\.\d+\.\d+|"
            r"192\.168\.\d+\.\d+|"
            r"172\.(1[6-9]|2\d|3[01])\.\d+\.\d+"
            r")(:\d+)?$"
        )
    return {
        "allow_origin_regex": regex,
        "allow_methods": ["*"],
        "allow_headers": ["*"],
    }


def resolve_under(root: "os.PathLike[str] | str", candidate: Any) -> Path:
    """Resolve ``candidate`` (absolute or relative to ``root``) and require it
    to stay inside ``root``. Raises ValueError on path traversal."""
    root_path = Path(root).resolve()
    raw = Path(str(candidate))
    target = raw if raw.is_absolute() else root_path / raw
    resolved = target.resolve()
    # Use normcase/commonpath so Windows drive-letter / case differences match.
    try:
        root_norm = os.path.normcase(str(root_path))
        target_norm = os.path.normcase(str(resolved))
        if os.path.commonpath([root_norm, target_norm]) != root_norm:
            raise ValueError(f"path escapes allowed root: {candidate}")
    except ValueError as exc:
        raise ValueError(f"path escapes allowed root: {candidate}") from exc
    return resolved


def write_text_atomic(path: "os.PathLike[str] | str", text: str, encoding: str = "utf-8") -> None:
    """Write text via a unique temp file + os.replace (safe across processes)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(
        f"{target.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    try:
        tmp.write_text(text, encoding=encoding)
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def write_jsonl_atomic(path: "os.PathLike[str] | str", records: Iterable[Dict[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(
        f"{target.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json_dumps(rec) + "\n")
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def split_path_list(value: Optional[str]) -> Sequence[str]:
    if not value:
        return []
    return [part.strip() for part in value.split(",") if part.strip()]
