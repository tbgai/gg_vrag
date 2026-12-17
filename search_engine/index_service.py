"""Asynchronous index-build service for VRAG.

Decouples the expensive ingest -> embed -> FAISS -> warmup pipeline from the
live search API. Submit a job and poll it; the build runs in a background
worker that yields GPU/CPU priority to live queries.

    python search_engine/index_service.py            # port 8014

    curl -X POST http://127.0.0.1:8014/jobs \
      -H 'Content-Type: application/json' \
      -d '{"input":"search_engine/corpus/all","output":"search_engine/corpus/full_index"}'
    curl http://127.0.0.1:8014/jobs/<job_id>

Environment:
    VRAG_INDEX_PORT        service port (default 8014)
    VRAG_WEMM_URL          WeMM service (default http://127.0.0.1:8013)
    VRAG_SEARCH_API_URL    search API for hot reload (default http://127.0.0.1:8001)
    VRAG_EMBED_MODEL       embedding model (default WeMM-Embedding-Omni-3B)
"""

from __future__ import annotations

import contextlib
import json
import os
import queue
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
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
    bind_host,
    cors_kwargs,
    resolve_under,
    wemm_doc_instruction,
    wemm_native_document,
    write_jsonl_atomic,
    write_text_atomic,
)
from search_engine.ingest import ingest  # noqa: E402
from search_engine.search_engine import SearchEngine  # noqa: E402

PORT = int(os.environ.get("VRAG_INDEX_PORT", "8014"))
WEMM_URL = os.environ.get("VRAG_WEMM_URL", "http://127.0.0.1:8013").rstrip("/")
SEARCH_API_URL = os.environ.get("VRAG_SEARCH_API_URL", "http://127.0.0.1:8001").rstrip("/")
DEFAULT_MODEL = os.environ.get("VRAG_EMBED_MODEL", "WeMM-Embedding-Omni-3B")
STATE_DIR = CORPUS_ROOT / ".index_jobs"
STATE_DIR.mkdir(parents=True, exist_ok=True)
STATE_FILE = STATE_DIR / "jobs.json"
MAX_JOB_HISTORY = int(os.environ.get("VRAG_JOB_HISTORY", "50"))

app = FastAPI(title="VRAG Async Index Builder", version="1.1")
# The corpus manager UI (8016) polls job progress cross-port; without CORS
# headers the browser silently blocks every /jobs/<id> fetch, so the build
# button appears dead even though the job runs fine.
app.add_middleware(CORSMiddleware, **cors_kwargs())

_jobs: Dict[str, Dict[str, Any]] = {}
_jobs_lock = threading.Lock()
_persist_lock = threading.Lock()
_queue: "queue.Queue[str]" = queue.Queue()
_active_job: Optional[str] = None


class JobRequest(BaseModel):
    input: str = "search_engine/corpus/all"
    output: str = "search_engine/corpus/full_index"
    model: str = DEFAULT_MODEL
    asr_model: str = "small"
    window: float = 10.0
    bs: int = 4
    force: bool = False            # force re-ingest / rebuild from scratch
    warmup: bool = True            # pre-encode native media for fast rerank
    reload_api: bool = True        # hot-swap the search API index when done
    # 可选：只对这些文件（uploads 下的相对路径，如 "video/xx.mp4"）做 ingest+embedding。
    # 其余已索引条目原样保留在 chunks.jsonl / 索引里，实现真正的「单文件/子集构建」。
    files: Optional[List[str]] = None


class _Tee:
    """Mirror stdout to a job log file and an in-memory tail."""

    def __init__(self, path: Path, job: Dict[str, Any]):
        # STATE_DIR 可能在运行中被清掉（如语料重置），先确保目录存在再开文件
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = path.open("a", encoding="utf-8")
        self.job = job

    def write(self, text: str) -> int:
        if text.strip():
            stamp = time.strftime("%H:%M:%S")
            line = f"[{stamp}] {text.rstrip()}"
            self.fh.write(line + "\n")
            self.fh.flush()
            with _jobs_lock:
                self.job["log"].append(line)
                if len(self.job["log"]) > 200:
                    self.job["log"] = self.job["log"][-200:]
        return len(text)

    def flush(self) -> None:
        self.fh.flush()

    def isatty(self) -> bool:
        # uvicorn/logging call sys.stdout.isatty() while stdout is redirected.
        return False

    def close(self) -> None:
        self.fh.close()


def _resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def _persist() -> None:
    """Serialize the job snapshot; never let a state write break a build."""
    try:
        with _persist_lock:
            with _jobs_lock:
                snapshot = {
                    jid: {k: v for k, v in job.items() if k != "log"}
                    for jid, job in _jobs.items()
                }
            # Recreate the directory lazily: it may be removed while running
            # (corpus reset). Unique tmp + atomic replace avoids clobbering.
            STATE_DIR.mkdir(parents=True, exist_ok=True)
            write_text_atomic(
                STATE_FILE, json.dumps(snapshot, ensure_ascii=False, indent=2)
            )
    except Exception as exc:
        print(f"[WARN] job state persist failed: {exc}")


def _set(job: Dict[str, Any], *, persist: bool = True, **fields: Any) -> None:
    with _jobs_lock:
        job.update(fields)
    if persist:
        _persist()


def _prune_jobs() -> None:
    """Keep only the newest MAX_JOB_HISTORY finished jobs + their log files."""
    if MAX_JOB_HISTORY <= 0:
        return
    finished_statuses = ("done", "failed", "cancelled", "interrupted")
    with _jobs_lock:
        finished = sorted(
            (job for job in _jobs.values() if job.get("status") in finished_statuses),
            key=lambda j: j.get("created_at") or 0,
            reverse=True,
        )
        removed_ids = [job["id"] for job in finished[MAX_JOB_HISTORY:]]
        for jid in removed_ids:
            _jobs.pop(jid, None)
    for jid in removed_ids:
        try:
            (STATE_DIR / f"{jid}.log").unlink()
        except OSError:
            pass


def _cancel_requested(job: Dict[str, Any]) -> bool:
    with _jobs_lock:
        return bool(job.get("cancel"))


def native_document(
    entry: Dict[str, Any], instruction: Optional[str] = None
) -> Dict[str, Any]:
    return wemm_native_document(entry, instruction)


_SEPARATORS = ("/", "\\")


def _chunk_abs_refs(rec: Dict[str, Any]) -> Set[str]:
    """chunk 记录对应的绝对源路径集合（统一斜杠、小写），用于按文件精确归档。"""
    refs: Set[str] = set()
    for key in ("source_path", "file_path"):
        v = rec.get(key)
        if not v:
            continue
        s = str(v)
        refs.add(s.replace("\\", "/").lower())
        try:
            refs.add(str(Path(s).resolve()).replace("\\", "/").lower())
        except OSError:
            pass
    return refs


def _run_ingest(job: Dict[str, Any], out: Path) -> Path:
    jsonl = out / "chunks.jsonl"
    _set(job, stage="ingest", message="Splitting corpus into chunks")

    files: Optional[List[str]] = job.get("files")
    if files:
        # ---- 按文件子集重建 chunks.jsonl ----
        # 只对指定文件重新 chunk；其余既有 chunk 原样保留，这样单文件构建
        # 不会重算/丢失其他语料，也不用全量扫描上传目录。
        # 直接把真实路径传给 ingest（不再复制到临时目录）：Windows 上
        # symlink 常因权限失败，复制既昂贵又会让 uid 随临时路径漂移。
        input_root = _resolve(job["input"])
        resolved_sources: List[Path] = []
        for raw in files:
            rel = str(raw or "").strip().replace("\\", "/").lstrip("/")
            if not rel:
                continue
            try:
                src = resolve_under(input_root, rel)
            except ValueError:
                print(f"[WARN] subset ingest: path escapes input root: {rel}")
                continue
            if not src.is_file() and len(Path(rel).parts) == 1:
                # 只给了文件名：在上传目录里按名字找
                hits = [p for p in input_root.rglob(src.name) if p.is_file()]
                if hits:
                    src = hits[0]
            if src.is_file():
                resolved_sources.append(src.resolve())
            else:
                print(f"[WARN] subset ingest: source file missing: {rel}")

        if not resolved_sources:
            print("Subset ingest: no valid target files; keeping existing chunks")
            return jsonl

        # 解析后的绝对路径（统一斜杠小写），用于判断旧 chunk 是否属于本轮目标
        target_abs = {str(p).replace("\\", "/").lower() for p in resolved_sources}
        target_names = {p.name.lower() for p in resolved_sources}

        keep: List[Dict[str, Any]] = []
        if jsonl.exists():
            with jsonl.open(encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    rec_abs = _chunk_abs_refs(rec)
                    if rec_abs & target_abs:
                        continue
                    # 清理历史版本产生的临时目录记录（source_path 为 vrag_subset_*）
                    if (
                        str(rec.get("source_name", "")).lower() in target_names
                        and (not rec_abs or any("vrag_subset_" in r for r in rec_abs))
                    ):
                        continue
                    keep.append(rec)

        # 临时输出放在同一 index 目录下，保证 .chunks 媒体缓存目录一致。
        tmp_jsonl = jsonl.with_name(f"chunks.subset.{uuid.uuid4().hex[:8]}.jsonl.tmp")
        built_at = int(time.time())
        try:
            try:
                new_chunks = ingest(
                    input_root, tmp_jsonl,
                    asr_model=job["asr_model"], window=job["window"],
                    indexed_at=built_at, files=resolved_sources,
                )
            except Exception as exc:
                print(f"[WARN] subset ingest failed ({exc})")
                new_chunks = []
            for rec in new_chunks:
                rec["indexed_at"] = built_at

            if new_chunks:
                merged = keep + new_chunks
                # 去重：按 uid，否则按 (source_name, type, location, preview)
                seen = set()
                final: List[Dict[str, Any]] = []
                for rec in merged:
                    key = rec.get("uid") or (
                        rec.get("source_name"), rec.get("type"),
                        json.dumps(rec.get("location", {}), sort_keys=True, ensure_ascii=False),
                        rec.get("preview"),
                    )
                    if key in seen:
                        continue
                    seen.add(key)
                    final.append(rec)
                write_jsonl_atomic(jsonl, final)
                print(
                    f"Subset ingest: targets={[p.name for p in resolved_sources]} "
                    f"new={len(new_chunks)} kept={len(keep)} total={len(final)}"
                )
            else:
                print("Subset ingest produced no chunks; existing chunks kept intact")
        finally:
            if tmp_jsonl.exists():
                try:
                    tmp_jsonl.unlink()
                except OSError:
                    pass
        return jsonl

    if job["force"] or not jsonl.exists():
        ingest(
            _resolve(job["input"]), jsonl,
            asr_model=job["asr_model"], window=job["window"],
            indexed_at=int(time.time()),
        )
        return jsonl

    # Incremental: ingest always rebuilds chunks.jsonl from the input tree,
    # but the embedding layer dedups by stable uid, so already-indexed chunks
    # cost nothing. Without this re-ingest, files added to the corpus after
    # the last build would never enter the index (chunks.jsonl is a full
    # snapshot, not an append-only log).
    input_root = _resolve(job["input"])
    if input_root.is_dir() and any(input_root.rglob("*")):
        try:
            # Carry each record's previous indexed_at forward so a full
            # re-ingest doesn't reset already-indexed files to "now".
            prev_times = _existing_indexed_at(jsonl)
            ingest(input_root, jsonl,
                   asr_model=job["asr_model"], window=job["window"])
            _apply_inherited_times(jsonl, prev_times)
        except Exception as exc:
            print(f"[WARN] re-ingest failed ({exc}); keeping existing chunks")
    else:
        print(f"Reusing existing chunks: {jsonl} (input empty or missing)")
    return jsonl


def _existing_indexed_at(jsonl: Path) -> Dict[str, int]:
    """chunks.jsonl 里每个 uid 最近一次记录的 indexed_at。"""
    times: Dict[str, int] = {}
    if not jsonl.exists():
        return times
    with jsonl.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            uid = rec.get("uid")
            if uid and rec.get("indexed_at"):
                times[str(uid)] = int(rec["indexed_at"])
    return times


def _apply_inherited_times(jsonl: Path, prev_times: Dict[str, int]) -> None:
    """全量重写 chunks.jsonl 后，保留已有 uid 的原构建时间；新 uid 用当前时间。"""
    now = int(time.time())
    records: List[Dict[str, Any]] = []
    with jsonl.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            uid = str(rec.get("uid") or "")
            rec["indexed_at"] = prev_times.get(uid, now)
            records.append(rec)
    write_jsonl_atomic(jsonl, records)


def _run_embedding(job: Dict[str, Any], jsonl: Path, out: Path) -> None:
    _set(job, stage="embedding", message="Encoding new chunks (low priority)")
    # Builds must yield the inference gate to live queries.
    os.environ["VRAG_WEMM_PRIORITY"] = "low"
    os.environ.setdefault("VRAG_WEMM_URL", WEMM_URL)
    engine = SearchEngine(job["model"])

    def progress(indexed: int, total: int, failed: int) -> None:
        _set(job, persist=False, done=indexed, total=total, failed=failed,
             message=f"Encoded {indexed}/{total} new chunks")

    stats = engine.build_index(
        jsonl, out, bs=job["bs"],
        force=job["force"],
        progress_callback=progress,
        should_cancel=lambda: _cancel_requested(job),
    )
    _set(job, done=stats["indexed"], total=stats["new"], failed=stats["failed"],
         vectors=stats["total"])
    print(f"Index ready: {stats['total']} vectors, {stats['failed']} failures")


def _run_warmup(job: Dict[str, Any], jsonl: Path) -> None:
    if _cancel_requested(job):
        return
    if not job.get("warmup", True):
        return
    _set(job, stage="warmup", message="Pre-encoding native media for rerank")
    # Must include the same instruction prefix used by the search scorer,
    # otherwise warmup fills cache keys that /score never looks up.
    instruction = wemm_doc_instruction()
    documents: List[Dict[str, Any]] = []
    with jsonl.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                documents.append(native_document(json.loads(line), instruction))
    try:
        resp = requests.post(
            WEMM_URL + "/warmup",
            json={"documents": documents, "dimension": 2048},
            timeout=60,
        )
        resp.raise_for_status()
        info = resp.json()
        print(f"warmup: {info}")
        _set(job, done=0, total=info.get("documents", 0))
        failures = 0
        while True:
            if _cancel_requested(job):
                try:
                    requests.post(WEMM_URL + "/warmup/cancel", timeout=10)
                except Exception:
                    pass
                print("warmup cancelled")
                break
            try:
                health = requests.get(WEMM_URL + "/health", timeout=30).json()
                state = health.get("warmup", {})
                failures = 0
            except Exception as exc:
                failures += 1
                print(f"[WARN] warmup status poll failed ({exc}); retry {failures}")
                if failures >= 5:
                    print("[WARN] giving up on warmup status polling")
                    break
                time.sleep(3)
                continue
            _set(job, done=state.get("done", 0), total=state.get("total", 0))
            if not state.get("running"):
                break
            time.sleep(3)
    except Exception as exc:
        print(f"[WARN] warmup unavailable ({exc}); skipping")


def _run_reload(job: Dict[str, Any]) -> None:
    if _cancel_requested(job) or not job["reload_api"]:
        return
    _set(job, stage="reload", message="Hot-swapping search API index")
    try:
        resp = requests.post(
            SEARCH_API_URL + "/admin/reload",
            json={"corpus_paths": [job["output"]]},
            timeout=30,
        )
        print(f"reload: {resp.status_code} {resp.text[:300]}")
    except Exception as exc:
        print(f"[WARN] search API reload failed ({exc}); index files are still updated on disk")
        _set(job, message="Index built but search API reload failed; call /admin/reload manually")


def _worker() -> None:
    global _active_job
    while True:
        job_id = _queue.get()
        with _jobs_lock:
            job = _jobs.get(job_id)
            _active_job = job_id
        if job is None:
            _queue.task_done()
            continue
        log_path = STATE_DIR / f"{job_id}.log"
        try:
            tee = _Tee(log_path, job)
        except Exception as exc:
            # 连日志文件都打不开也不能让 worker 线程死掉（否则之后所有任务
            # 都会卡在 queued 无人处理）；标记失败继续下一个任务。
            _set(job, status="failed", stage="failed",
                 message=f"cannot open job log: {exc}", finished_at=time.time())
            with _jobs_lock:
                _active_job = None
            _queue.task_done()
            continue
        try:
            _set(job, status="running", started_at=time.time(), stage="starting", message="")
            with contextlib.redirect_stdout(tee):
                out = _resolve(job["output"])
                out.mkdir(parents=True, exist_ok=True)
                jsonl = _run_ingest(job, out)
                _run_embedding(job, jsonl, out)
                _run_warmup(job, jsonl)
                _run_reload(job)
            final = "cancelled" if _cancel_requested(job) else "done"
            _set(job, status=final, stage=final,
                 message="Cancelled" if final == "cancelled" else "Index up to date",
                 finished_at=time.time())
        except Exception as exc:
            with contextlib.redirect_stdout(tee):
                traceback.print_exc()
            _set(job, status="failed", stage="failed", message=str(exc),
                 finished_at=time.time())
        finally:
            tee.close()
            with _jobs_lock:
                _active_job = None
            _queue.task_done()


threading.Thread(target=_worker, daemon=True).start()

# Restore previously submitted jobs (only queued ones are re-queued).
if STATE_FILE.exists():
    try:
        saved = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        for jid, job in saved.items():
            job["log"] = []
            if job.get("status") == "running":
                job["status"] = "interrupted"
                job["message"] = "Service restarted while running; resubmit to continue"
            requeue = job.get("status") == "queued"
            _jobs[jid] = job
            if requeue:
                # Delay until uvicorn has started: a worker picking this up
                # during module import would redirect stdout mid-startup.
                threading.Timer(2.0, _queue.put, args=(jid,)).start()
        _persist()
    except Exception as exc:
        print(f"[WARN] could not restore job state: {exc}")


def _public(job: Dict[str, Any]) -> Dict[str, Any]:
    with _jobs_lock:
        data = {k: v for k, v in job.items() if k != "cancel"}
        data["log"] = list(job.get("log", []))[-30:]
    if data.get("started_at") and data.get("status") == "running":
        data["elapsed"] = round(time.time() - data["started_at"], 1)
    return data


@app.get("/health")
async def health() -> Dict[str, Any]:
    with _jobs_lock:
        return {
            "status": "ok",
            "running": _active_job,
            "queued": _queue.qsize(),
            "jobs": len(_jobs),
            "wemm_url": WEMM_URL,
            "search_api": SEARCH_API_URL,
            "default_model": DEFAULT_MODEL,
        }


@app.post("/jobs")
async def submit(request: JobRequest) -> Dict[str, Any]:
    # Restrict corpus paths to the project corpus tree (prevents arbitrary
    # directory ingest / writing chunks.jsonl outside the corpus).
    def _corpus_path(value: str) -> Path:
        raw = Path(value)
        candidate = raw if raw.is_absolute() else PROJECT_ROOT / raw
        return resolve_under(CORPUS_ROOT, candidate)

    try:
        input_path = _corpus_path(request.input)
        _corpus_path(request.output)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if request.files:
        for rel in request.files:
            try:
                resolve_under(input_path, rel)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"invalid file ref: {rel}") from exc
    job_id = uuid.uuid4().hex[:12]
    job: Dict[str, Any] = {
        "id": job_id,
        "status": "queued",
        "stage": "queued",
        "message": "Waiting for worker",
        "done": 0,
        "total": 0,
        "failed": 0,
        "vectors": 0,
        "created_at": time.time(),
        "started_at": None,
        "finished_at": None,
        "cancel": False,
        "log": [],
        **request.model_dump(),
    }
    with _jobs_lock:
        _jobs[job_id] = job
    _prune_jobs()
    _queue.put(job_id)
    _persist()
    return {"job_id": job_id, "status": "queued", "poll": f"/jobs/{job_id}"}


@app.get("/jobs")
def list_jobs() -> Dict[str, Any]:
    # _public() takes _jobs_lock itself, so only hold it for the snapshot.
    with _jobs_lock:
        jobs = list(_jobs.values())
    items = [_public(job) for job in jobs]
    return {"jobs": sorted(items, key=lambda x: x["created_at"], reverse=True)}


@app.get("/jobs/{job_id}")
async def get_job(job_id: str) -> Dict[str, Any]:
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Unknown job: {job_id}")
    return _public(job)


@app.post("/jobs/{job_id}/cancel")
async def cancel_job(job_id: str) -> Dict[str, Any]:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Unknown job: {job_id}")
        if job["status"] in ("done", "failed", "cancelled"):
            return {"status": job["status"], "message": "Job already finished"}
        job["cancel"] = True
        job["message"] = "Cancellation requested"
    _persist()
    return {"status": "cancel_requested", "job_id": job_id}


if __name__ == "__main__":
    uvicorn.run(app, host=bind_host(), port=PORT)
