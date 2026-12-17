"""Corpus management backend for VRAG.

Small FastAPI service that fronts the ingest pipeline with a web UI:

  * upload multimodal files, auto-sorted into per-modality directories
  * list / delete uploaded corpus files (with chunk cleanup)
  * trigger async index builds (submits jobs to the 8014 index service)

    python search_engine/corpus_api.py        # port 8016

Storage layout (mirrors search_engine/ingest.py conventions so the async
index service can ingest the whole "uploads" tree directly):

    search_engine/corpus/uploads/
        text/   *.txt *.md *.json
        table/  *.csv *.tsv *.xlsx *.xls
        image/  *.jpg *.jpeg *.png *.webp *.bmp
        audio/  *.mp3 *.wav *.m4a *.flac *.ogg *.aac
        video/  *.mp4 *.mov *.mkv *.avi *.webm

Files outside these extensions are rejected up front. Index jobs are always
incremental (force=False): ingest reuses chunks.jsonl and the embedding layer
skips already-indexed chunks, so rebuilding after adding one file only costs
that file's embedding time.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import requests
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn

SEARCH_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SEARCH_DIR.parent
# Project root must win over search_engine.py inside SEARCH_DIR.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SEARCH_DIR) not in sys.path:
    sys.path.append(str(SEARCH_DIR))

from search_engine.config import (  # noqa: E402
    CORPUS_ROOT,
    DEFAULT_EMBED_MODEL,
    EXT_MODALITY,
    MODALITY_EXT,
    bind_host,
    cors_kwargs,
    index_file_paths,
    resolve_under,
    write_jsonl_atomic,
    write_text_atomic,
)

PORT = int(os.environ.get("VRAG_CORPUS_PORT", "8016"))
INDEX_URL = os.environ.get("VRAG_INDEX_URL", "http://127.0.0.1:8014").rstrip("/")
SEARCH_URL = os.environ.get("VRAG_SEARCH_URL", "http://127.0.0.1:8001").rstrip("/")

UPLOAD_ROOT = Path(
    os.environ.get("VRAG_UPLOAD_DIR", str(CORPUS_ROOT / "uploads"))
)
UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)

_INDEX_DIR_RAW = Path(os.environ.get("VRAG_INDEX_OUTPUT", str(CORPUS_ROOT / "full_index")))
INDEX_DIR = _INDEX_DIR_RAW if _INDEX_DIR_RAW.is_absolute() else PROJECT_ROOT / _INDEX_DIR_RAW
INDEX_MODEL = os.environ.get("VRAG_EMBED_MODEL", DEFAULT_EMBED_MODEL)

# Upload size guard (0 disables the limit).
MAX_UPLOAD_MB = int(os.environ.get("VRAG_MAX_UPLOAD_MB", "2048"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024 if MAX_UPLOAD_MB > 0 else 0

app = FastAPI(title="VRAG Corpus Manager", version="1.1")
app.add_middleware(CORSMiddleware, **cors_kwargs())

# Serve uploaded files (previews / direct open) and the management page only.
DEMO_DIR = PROJECT_ROOT / "demo"
UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
app.mount("/files", StaticFiles(directory=str(UPLOAD_ROOT)), name="files")


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/ui/corpus_manager.html")


@app.get("/ui/corpus_manager.html", include_in_schema=False)
def corpus_ui():
    page = DEMO_DIR / "corpus_manager.html"
    if not page.is_file():
        raise HTTPException(status_code=404, detail="corpus_manager.html not found")
    return FileResponse(page, headers={"Cache-Control": "no-store"})


def _modality_of(name: str) -> Optional[str]:
    return EXT_MODALITY.get(Path(name).suffix.lower())


def _safe(name: str) -> str:
    """Sanitize a filename to a safe basename (no separators/traversal/控制字符)."""
    base = Path(str(name).replace("\\", "/")).name.strip().strip(".")
    base = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", base)
    if not base or base in (".", ".."):
        base = "file"
    return base


def _unique(target: Path) -> Path:
    if not target.exists():
        return target
    stem, suffix = target.stem, target.suffix
    for i in range(1, 10000):
        candidate = target.with_name(f"{stem} ({i}){suffix}")
        if not candidate.exists():
            return candidate
    raise HTTPException(status_code=500, detail=f"too many duplicates of {target.name}")


UPLOAD_TIMES_FILE = CORPUS_ROOT / ".upload_times.json"
_times_lock = threading.Lock()


def _read_upload_times() -> Dict[str, int]:
    try:
        if UPLOAD_TIMES_FILE.exists():
            data = json.loads(UPLOAD_TIMES_FILE.read_text(encoding="utf-8"))
            return {str(k): int(v) for k, v in data.items()}
    except Exception:
        pass
    return {}


def _load_upload_times() -> Dict[str, int]:
    with _times_lock:
        return _read_upload_times()


def _update_upload_times(
    added: Optional[Dict[str, int]] = None,
    removed: Iterable[str] = (),
) -> None:
    """Atomically update upload timestamps in one read-modify-write pass."""
    with _times_lock:
        times = _read_upload_times()
        if added:
            times.update({str(k): int(v) for k, v in added.items()})
        for key in removed:
            times.pop(key, None)
        try:
            write_text_atomic(
                UPLOAD_TIMES_FILE,
                json.dumps(times, ensure_ascii=False, indent=1),
            )
        except Exception:
            pass


def _list_entries() -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    times = _load_upload_times()
    for mod in sorted(MODALITY_EXT):
        folder = UPLOAD_ROOT / mod
        if not folder.exists():
            continue
        for f in sorted(folder.iterdir(), key=lambda p: p.name.lower()):
            if not (f.is_file() and f.suffix.lower() in MODALITY_EXT[mod]):
                continue
            st = f.stat()
            key = f"{mod}/{f.name}"
            entries.append({
                "modality": mod,
                "name": f.name,
                "path": f.relative_to(PROJECT_ROOT).as_posix(),
                "size": st.st_size,
                "modified": int(st.st_mtime),
                "uploaded_at": times.get(key) or int(st.st_mtime),
            })
    # Default order: most recently uploaded first (newest -> oldest).
    entries.sort(
        key=lambda e: (e["uploaded_at"], e["modified"], e["name"].lower()),
        reverse=True,
    )
    return entries


def _norm_ref(value: Any) -> str:
    return str(Path(str(value)).resolve()).replace("\\", "/").lower()


def _target_key(target: Path) -> str:
    try:
        return _norm_ref(target)
    except Exception:
        return str(target).replace("\\", "/").lower()


def _rec_matches_file(rec: Dict[str, Any], target: Path) -> bool:
    """chunk/索引条目是否属于目标上传文件（按 source_path/file_path 精确匹配）。

    历史数据里 source_path 可能因早期子集构建写成临时目录
    （vrag_subset_*），只有在这种情况下才回退到 source_name 匹配；
    正常语料严格按绝对路径匹配，避免误伤其它目录下的同名文件。
    """
    want = _target_key(target)
    refs = set()
    for key in ("source_path", "file_path"):
        v = rec.get(key)
        if v:
            try:
                refs.add(_norm_ref(v))
            except Exception:
                refs.add(str(v).replace("\\", "/").lower())
    if want in refs:
        return True
    if not rec.get("source_name") or str(rec["source_name"]).lower() != target.name.lower():
        return False
    # 仅兜底历史临时目录记录 / 缺失路径引用
    if not refs:
        return True
    if any("vrag_subset_" in r for r in refs):
        return True
    if all(not Path(r).exists() for r in refs):
        return True
    return False


def _index_busy() -> Optional[str]:
    """Return active job id when the index service is building/queued."""
    try:
        resp = requests.get(INDEX_URL + "/health", timeout=3)
        resp.raise_for_status()
        info = resp.json()
        if info.get("running") or info.get("queued", 0) > 0:
            return str(info.get("running") or "queued")
    except Exception:
        return None
    return None


def _purge_files_from_index(targets: List[Path]) -> Dict[str, Dict[str, Any]]:
    """Batch-purge multiple upload files from chunks/index/FAISS and hot reload once."""
    import faiss
    import numpy as np

    stats: Dict[str, Dict[str, Any]] = {
        _target_key(t): {
            "chunks_removed": 0,
            "vectors_removed": 0,
            "media_removed": 0,
            "reloaded": False,
            "error": None,
        }
        for t in targets
    }
    if not targets:
        return stats

    chunks_file = INDEX_DIR / "chunks.jsonl"
    faiss_file, data_file, meta_file = index_file_paths(INDEX_DIR, INDEX_MODEL)

    def match_index(rec: Dict[str, Any]) -> Optional[int]:
        for i, target in enumerate(targets):
            if _rec_matches_file(rec, target):
                return i
        return None

    # ---- 1) chunks.jsonl（一次读写） ----
    media_by_target: List[List[str]] = [[] for _ in targets]
    if chunks_file.exists():
        keep: List[Dict[str, Any]] = []
        removed_any = False
        with chunks_file.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                mi = match_index(rec)
                if mi is None:
                    keep.append(rec)
                    continue
                removed_any = True
                stats[_target_key(targets[mi])]["chunks_removed"] += 1
                fp = rec.get("file_path")
                if fp:
                    media_by_target[mi].append(fp)
        if removed_any:
            write_jsonl_atomic(chunks_file, keep)

    # ---- 2) .chunks 媒体副本 ----
    chunk_cache = INDEX_DIR / ".chunks"
    for i, target in enumerate(targets):
        key = _target_key(target)
        for fp in media_by_target[i]:
            p = Path(fp)
            if not p.is_absolute():
                p = PROJECT_ROOT / p
            try:
                if p.is_file():
                    p.unlink()
                    stats[key]["media_removed"] += 1
            except OSError:
                pass
    if chunk_cache.exists():
        modality_dirs = {
            "audio": chunk_cache / "audio",
            "video": chunk_cache / "video",
            "image": chunk_cache / "image",
        }
        for target in targets:
            key = _target_key(target)
            stem = target.stem.lower()
            # Only clean the target modality's cache subtree so a.mp3 does not
            # remove clips generated for an unrelated a.mp4.
            folder = modality_dirs.get(target.parent.name)
            if not folder or not folder.is_dir():
                continue
            for p in folder.rglob("*"):
                if p.is_file() and p.name.lower().startswith(stem + "__"):
                    try:
                        p.unlink()
                        stats[key]["media_removed"] += 1
                    except OSError:
                        pass

    # ---- 3) file_data_list + FAISS（一次重建） ----
    vectors_removed_any = False
    if data_file.exists():
        rows: List[Dict[str, Any]] = []
        malformed = False
        try:
            with data_file.open(encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        rows.append(json.loads(line))
        except (OSError, json.JSONDecodeError):
            malformed = True
        if malformed:
            for key in stats:
                stats[key]["error"] = "file_data_list.jsonl parse failed"
        else:
            keep_idx: List[int] = []
            for idx, rec in enumerate(rows):
                mi = match_index(rec)
                if mi is None:
                    keep_idx.append(idx)
                else:
                    stats[_target_key(targets[mi])]["vectors_removed"] += 1
                    vectors_removed_any = True
            if vectors_removed_any:
                try:
                    old_index = faiss.read_index(str(faiss_file))
                    dim = old_index.d
                    new_index = faiss.IndexFlatIP(dim)
                    if keep_idx:
                        try:
                            all_vecs = np.asarray(old_index.reconstruct_n(0, old_index.ntotal), dtype="float32")
                            kept_vecs = all_vecs[keep_idx]
                        except Exception:
                            kept_vecs = np.vstack(
                                [old_index.reconstruct(i) for i in keep_idx]
                            ).astype("float32")
                        new_index.add(kept_vecs)
                    tmp_faiss = faiss_file.with_name(
                        faiss_file.name + f".{os.getpid()}.tmp"
                    )
                    try:
                        faiss.write_index(new_index, str(tmp_faiss))
                        os.replace(tmp_faiss, faiss_file)
                    finally:
                        if tmp_faiss.exists():
                            try:
                                tmp_faiss.unlink()
                            except OSError:
                                pass
                    write_jsonl_atomic(data_file, (rows[i] for i in keep_idx))
                    meta = (
                        json.loads(meta_file.read_text(encoding="utf-8"))
                        if meta_file.exists()
                        else {}
                    )
                    meta["num_vectors"] = new_index.ntotal
                    meta["vector_dimension"] = dim
                    write_text_atomic(
                        meta_file, json.dumps(meta, ensure_ascii=False, indent=2)
                    )
                except Exception as exc:
                    for key in stats:
                        stats[key]["error"] = f"faiss rebuild failed: {exc}"

    # ---- 4) 热加载检索服务（一次） ----
    if vectors_removed_any and all(not s["error"] for s in stats.values()):
        try:
            try:
                reload_path = INDEX_DIR.resolve().relative_to(PROJECT_ROOT).as_posix()
            except ValueError:
                reload_path = str(INDEX_DIR)
            r = requests.post(
                SEARCH_URL + "/admin/reload",
                json={"corpus_paths": [reload_path]},
                timeout=30,
            )
            ok = r.status_code == 200
            for key in stats:
                stats[key]["reloaded"] = ok
                if not ok:
                    stats[key]["error"] = f"reload HTTP {r.status_code}"
        except Exception as exc:
            for key in stats:
                stats[key]["error"] = f"reload failed: {exc}"
    return stats


def _chunk_stats_for(paths: List[Path], chunks_file: Path) -> List[Dict[str, Any]]:
    """每个文件已索引的 chunk 数 + chunks.jsonl 条目最早构建时间（indexed_at）。"""
    stats = [{"chunks": 0, "indexed_at": None} for _ in paths]
    if not chunks_file.exists():
        return stats
    try:
        built_at = int(chunks_file.stat().st_mtime)
        targets = []
        for p in paths:
            targets.append({_norm_ref(p), _norm_ref(p.resolve())})

        with chunks_file.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                refs = {_norm_ref(rec[k]) for k in ("file_path", "source_path") if rec.get(k)}
                for i, cand in enumerate(targets):
                    if refs & cand:
                        stats[i]["chunks"] += 1
                        ts = rec.get("indexed_at") or rec.get("last_build_at") or built_at
                        stats[i]["indexed_at"] = max(stats[i]["indexed_at"] or 0, int(ts)) or None
                        break
    except Exception:
        pass
    return stats


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "upload_root": str(UPLOAD_ROOT),
        "index_url": INDEX_URL,
        "search_url": SEARCH_URL,
        "index_dir": str(INDEX_DIR),
        "index_model": INDEX_MODEL,
        "modalities": {m: len(list((UPLOAD_ROOT / m).glob("*"))) for m in MODALITY_EXT},
    }


@app.get("/files")
def list_files() -> Dict[str, Any]:
    entries = _list_entries()
    chunks_file = INDEX_DIR / "chunks.jsonl"
    paths = [UPLOAD_ROOT / e["modality"] / e["name"] for e in entries]
    stats = _chunk_stats_for(paths, chunks_file)
    for e, s in zip(entries, stats):
        e["chunks"] = s["chunks"]
        e["indexed_at"] = s["indexed_at"]
    return {"files": entries, "total": len(entries)}


@app.post("/upload")
def upload(files: List[UploadFile] = File(...)) -> Dict[str, Any]:
    """Save uploaded files (sync route => runs in FastAPI threadpool)."""
    saved: List[Dict[str, Any]] = []
    rejected: List[Dict[str, str]] = []
    times: Dict[str, int] = {}
    for f in files:
        original = f.filename or ""
        modality = _modality_of(original)
        if modality is None:
            rejected.append({
                "name": original,
                "reason": "不支持的文件类型（支持：文本/表格/图片/音频/视频）",
            })
            continue
        safe_name = _safe(original)
        target_dir = UPLOAD_ROOT / modality
        target_dir.mkdir(parents=True, exist_ok=True)
        target = _unique(target_dir / safe_name)
        size = 0
        too_large = False
        try:
            with target.open("wb") as out:
                while True:
                    block = f.file.read(1024 * 1024)
                    if not block:
                        break
                    size += len(block)
                    if MAX_UPLOAD_BYTES and size > MAX_UPLOAD_BYTES:
                        too_large = True
                        break
                    out.write(block)
            if too_large:
                target.unlink(missing_ok=True)
                rejected.append({
                    "name": original,
                    "reason": f"文件超过上限 {MAX_UPLOAD_MB} MB",
                })
                continue
        except Exception as exc:
            try:
                target.unlink(missing_ok=True)
            except OSError:
                pass
            rejected.append({"name": original, "reason": f"保存失败：{exc}"})
            continue
        saved.append({
            "modality": modality,
            "name": target.name,
            "path": target.relative_to(PROJECT_ROOT).as_posix(),
            "size": size,
        })
        times[f"{modality}/{target.name}"] = int(time.time())
    if times:
        _update_upload_times(added=times)
    return {"saved": saved, "rejected": rejected}


class ImportPathsBody(BaseModel):
    paths: List[str]


@app.post("/import_paths")
def import_paths(body: ImportPathsBody) -> Dict[str, Any]:
    """按本地绝对路径导入语料。

    内嵌预览面板可能不把文件选择器的结果回传给页面（FileList 为空），
    这条通道完全绕开浏览器文件交互：服务端直接复制本地文件到 uploads。
    """
    saved: List[Dict[str, Any]] = []
    rejected: List[Dict[str, str]] = []
    times: Dict[str, int] = {}
    for raw in body.paths:
        p = raw.strip().strip('"').strip("'")
        if not p:
            continue
        src = Path(p)
        if not src.is_file():
            rejected.append({"name": p, "reason": "文件不存在或不是普通文件"})
            continue
        modality = _modality_of(src.name)
        if modality is None:
            rejected.append({"name": src.name, "reason": "不支持的文件类型"})
            continue
        try:
            size = src.stat().st_size
        except OSError as exc:
            rejected.append({"name": src.name, "reason": f"无法读取文件信息：{exc}"})
            continue
        if MAX_UPLOAD_BYTES and size > MAX_UPLOAD_BYTES:
            rejected.append({"name": src.name, "reason": f"文件超过上限 {MAX_UPLOAD_MB} MB"})
            continue
        target_dir = UPLOAD_ROOT / modality
        target_dir.mkdir(parents=True, exist_ok=True)
        target = _unique(target_dir / _safe(src.name))
        try:
            shutil.copy2(src, target)
        except Exception as exc:
            try:
                target.unlink(missing_ok=True)
            except OSError:
                pass
            rejected.append({"name": src.name, "reason": f"复制失败：{exc}"})
            continue
        saved.append({
            "modality": modality,
            "name": target.name,
            "path": target.relative_to(PROJECT_ROOT).as_posix(),
            "size": size,
        })
        times[f"{modality}/{target.name}"] = int(time.time())
    if times:
        _update_upload_times(added=times)
    return {"saved": saved, "rejected": rejected}


class DeleteBody(BaseModel):
    files: List[Dict[str, str]]


@app.post("/delete")
def delete(body: DeleteBody) -> Dict[str, Any]:
    """完整删除语料：原始文件 + 索引里的 chunks/向量 + 媒体副本，并热加载检索服务。"""
    busy = _index_busy()
    if busy:
        raise HTTPException(
            status_code=409,
            detail=f"索引构建任务进行中（{busy}），请等待完成或取消后再删除",
        )
    deleted: List[str] = []
    missing: List[str] = []
    purged: List[Dict[str, Any]] = []
    drop_keys: List[str] = []
    targets: List[Path] = []
    target_meta: List[tuple] = []
    for item in body.files:
        modality = item.get("modality", "")
        raw_name = str(item.get("name", ""))
        name = _safe(raw_name)
        if modality not in MODALITY_EXT or not name or name != raw_name or Path(raw_name).name != raw_name:
            missing.append(f"{modality}/{raw_name}")
            continue
        target = UPLOAD_ROOT / modality / name
        targets.append(target)
        target_meta.append((modality, name, target))

    stats_by_target = _purge_files_from_index(targets) if targets else {}
    for modality, name, target in target_meta:
        key = f"{modality}/{name}"
        stats = stats_by_target.get(_target_key(target), {})
        try:
            if target.is_file():
                target.unlink()
                deleted.append(key)
                drop_keys.append(key)
            else:
                missing.append(key)
            if stats.get("chunks_removed") or stats.get("vectors_removed") or stats.get("media_removed") or stats.get("error"):
                purged.append({"file": key, **stats})
        except OSError as exc:
            missing.append(f"{key} ({exc})")
    if drop_keys:
        _update_upload_times(removed=drop_keys)
    return {"deleted": deleted, "missing": missing, "purged": purged}


class BuildBody(BaseModel):
    # Which corpus tree to ingest. Default: the uploads tree only.
    input: str = "search_engine/corpus/uploads"
    output: str = "search_engine/corpus/full_index"
    model: str = DEFAULT_EMBED_MODEL
    force: bool = False
    # 可选：只对这些文件（uploads 下的相对路径如 "video/xx.mp4"）做 ingest+embedding，
    # 其余已索引条目原样保留 —— 用于「只构建本行」和「勾选多个后批量构建（跳过已索引）」。
    files: Optional[List[str]] = None


def _corpus_path(value: str) -> Path:
    raw = Path(value)
    candidate = raw if raw.is_absolute() else PROJECT_ROOT / raw
    return resolve_under(CORPUS_ROOT, candidate)


@app.post("/build")
def build(body: BuildBody) -> Dict[str, Any]:
    """Submit an incremental index job to the async index service."""
    # Empty corpus is a no-op, fail loudly rather than rebuilding nothing.
    if not any((UPLOAD_ROOT / m).exists() and any((UPLOAD_ROOT / m).iterdir())
               for m in MODALITY_EXT):
        raise HTTPException(status_code=400, detail="上传目录为空，没有可构建索引的语料")

    try:
        _corpus_path(body.input)
        _corpus_path(body.output)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    files: List[str] = []
    if body.files is not None:
        for raw in body.files:
            ref = str(raw).strip().replace("\\", "/").lstrip("/")
            if not ref:
                continue
            try:
                resolved = resolve_under(UPLOAD_ROOT, ref)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"非法文件路径：{raw}") from exc
            if resolved.is_file():
                files.append(resolved.relative_to(UPLOAD_ROOT.resolve()).as_posix())
        if not files:
            raise HTTPException(status_code=400, detail="未指定要构建的文件（或文件不存在）")

    payload = {
        "input": body.input,
        "output": body.output,
        "model": body.model or INDEX_MODEL,
        "asr_model": "small",
        "window": 15.0,
        "bs": 4,
        "force": body.force,
        "warmup": False,   # never auto-warm: video forward passes stall queries
        "reload_api": True,
    }
    if body.files is not None:
        payload["files"] = files
    try:
        resp = requests.post(INDEX_URL + "/jobs", json=payload, timeout=30)
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"索引服务不可用（{INDEX_URL}）：{exc}。请先启动 search_engine/index_service.py",
        ) from exc


@app.get("/build/status")
def build_status() -> Dict[str, Any]:
    """Latest job + index service health for the management UI."""
    out: Dict[str, Any] = {
        "index_service": "down",
        "latest": None,
        "queued": 0,
        "index_url": INDEX_URL,
    }
    try:
        resp = requests.get(INDEX_URL + "/jobs", timeout=10)
        resp.raise_for_status()
        jobs = resp.json().get("jobs", [])
        out["index_service"] = "up"
        out["latest"] = jobs[0] if jobs else None
        out["queued"] = sum(1 for j in jobs if j.get("status") in ("queued", "running"))
    except Exception:
        pass
    try:
        resp = requests.get(SEARCH_URL + "/health", timeout=5)
        resp.raise_for_status()
        out["search"] = resp.json()
    except Exception:
        out["search"] = None
    return out


if __name__ == "__main__":
    uvicorn.run(app, host=bind_host(), port=PORT)
