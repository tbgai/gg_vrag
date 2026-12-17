"""CLI for the asynchronous index builder.

    python search_engine/index_job.py submit --input search_engine/corpus/all \
        --output search_engine/corpus/full_index
    python search_engine/index_job.py submit --watch
    python search_engine/index_job.py list
    python search_engine/index_job.py status <job_id>
    python search_engine/index_job.py watch <job_id>
    python search_engine/index_job.py cancel <job_id>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict

import requests

BASE = os.environ.get("VRAG_INDEX_URL", "http://127.0.0.1:8014").rstrip("/")


def _request(method: str, path: str, **kwargs: Any) -> Dict[str, Any]:
    resp = requests.request(method, BASE + path, timeout=30, **kwargs)
    resp.raise_for_status()
    return resp.json()


def _show(job: Dict[str, Any]) -> None:
    print(
        f"[{job['status']}] {job['id']} stage={job['stage']} "
        f"{job['done']}/{job['total']} failed={job['failed']} "
        f"vectors={job.get('vectors', 0)}  {job.get('message', '')}"
    )
    if job.get("elapsed"):
        print(f"  elapsed: {job['elapsed']}s")


def watch(job_id: str, interval: int = 3) -> None:
    last = ""
    while True:
        job = _request("GET", f"/jobs/{job_id}")
        signature = f"{job['stage']}|{job['done']}|{job['total']}|{job['status']}"
        if signature != last:
            _show(job)
            last = signature
        if job["status"] in ("done", "failed", "cancelled", "interrupted"):
            for line in job.get("log", [])[-12:]:
                print("   ", line)
            sys.exit(0 if job["status"] == "done" else 1)
        time.sleep(interval)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("submit", help="enqueue a build job")
    p.add_argument("--input", default="search_engine/corpus/all")
    p.add_argument("--output", default="search_engine/corpus/full_index")
    p.add_argument("--model", default=os.environ.get("VRAG_EMBED_MODEL", "WeMM-Embedding-Omni-3B"))
    p.add_argument("--asr-model", default="small")
    p.add_argument("--window", type=float, default=10.0)
    p.add_argument("--bs", type=int, default=4)
    p.add_argument("--force", action="store_true", help="re-ingest and rebuild from scratch")
    p.add_argument("--no-warmup", action="store_true")
    p.add_argument("--no-reload", action="store_true")
    p.add_argument("--watch", action="store_true", help="block until done")

    sub.add_parser("list", help="list jobs")
    for name in ("status", "watch", "cancel"):
        p = sub.add_parser(name)
        p.add_argument("job_id")
    args = parser.parse_args()

    if args.command == "submit":
        payload = {
            "input": args.input, "output": args.output, "model": args.model,
            "asr_model": args.asr_model, "window": args.window, "bs": args.bs,
            "force": args.force, "warmup": not args.no_warmup,
            "reload_api": not args.no_reload,
        }
        result = _request("POST", "/jobs", json=payload)
        print(json.dumps(result, ensure_ascii=False))
        if args.watch:
            watch(result["job_id"])
    elif args.command == "list":
        for job in _request("GET", "/jobs")["jobs"]:
            _show(job)
    elif args.command == "status":
        job = _request("GET", f"/jobs/{args.job_id}")
        _show(job)
        for line in job.get("log", []):
            print("   ", line)
    elif args.command == "watch":
        watch(args.job_id)
    elif args.command == "cancel":
        print(json.dumps(_request("POST", f"/jobs/{args.job_id}/cancel"), ensure_ascii=False))


if __name__ == "__main__":
    main()
