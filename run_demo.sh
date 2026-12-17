#!/bin/bash
# VRAG / VimRAG demo launcher (Git Bash / Linux / macOS)
#
#   ./run_demo.sh retrieval   # local multimodal search UI (no API key, recommended)
#   ./run_demo.sh search      # search API only (port 8001)
#   ./run_demo.sh vimrag      # VimRAG agent (needs DASHSCOPE_API_KEY)
#   ./run_demo.sh vrag        # VRAG agent (needs vLLM + A100)
#   ./run_demo.sh help
#
# Environment:
#   PYTHON             Python interpreter with torch/transformers installed
#   DASHSCOPE_API_KEY  required by `vimrag`
#   VRAG_CORPUS_PATHS  comma-separated index dirs loaded by the API

set -e

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

# Prefer an explicitly configured interpreter, then a Python that can import torch.
if [ -n "$PYTHON" ]; then
    PY="$PYTHON"
else
    PY=""
    for candidate in python3 python /d/Programs/Python313/python.exe; do
        if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c "import torch" >/dev/null 2>&1; then
            PY="$(command -v "$candidate")"
            break
        fi
    done
    if [ -z "$PY" ]; then
        echo "[ERROR] No Python with torch found. Install requirements.txt or set PYTHON=/path/to/python"
        exit 1
    fi
fi

SEARCH_PORT="${VRAG_API_PORT:-8001}"
UI_PORT="${VRAG_UI_PORT:-8501}"
WEMM_PORT="${VRAG_WEMM_PORT:-8013}"
INDEX_PORT="${VRAG_INDEX_PORT:-8014}"
CE_PORT="${VRAG_CE_PORT:-8015}"
CORPUS_PORT="${VRAG_CORPUS_PORT:-8016}"
WEMM_PY="$PROJECT_DIR/.venv-wemm/Scripts/python.exe"

# Official WeMM task-specific instruction (protected prefix on both sides).
# A/B: tools/ab_instruction.py -> shared-generic 13/14 top1 vs baseline 11/14,
# Recall@5 14/14 for both. Set VRAG_INSTRUCTION=0 to restore the baseline.
VRAG_INSTRUCTION_TEXT="Represent this content for retrieval."
if [ "${VRAG_INSTRUCTION:-1}" = "1" ]; then
    export VRAG_DOC_INSTRUCTION="$VRAG_INSTRUCTION_TEXT"
    export VRAG_QUERY_INSTRUCTION="$VRAG_INSTRUCTION_TEXT"
else
    unset VRAG_DOC_INSTRUCTION VRAG_QUERY_INSTRUCTION
fi

log() { echo "[INFO] $1"; }
warn() { echo "[WARN] $1"; }

wait_for_port() {
    local port=$1 name=$2 attempts="${VRAG_WAIT_SECONDS:-120}"
    log "Waiting for $name on port $port ..."
    for _ in $(seq 1 "$attempts"); do
        if "$PY" -c "import socket,sys; s=socket.socket(); s.settimeout(0.3); sys.exit(0 if s.connect_ex(('127.0.0.1',$port))==0 else 1)"; then
            log "$name is ready"
            return 0
        fi
        sleep 1
    done
    echo "[ERROR] $name did not start in ${attempts}s"
    return 1
}

start_wemm() {
    if "$PY" -c "import socket,sys; s=socket.socket(); sys.exit(0 if s.connect_ex(('127.0.0.1',$WEMM_PORT))==0 else 1)"; then
        log "WeMM embedding service already running on $WEMM_PORT"
        return 0
    fi
    if [ ! -x "$WEMM_PY" ]; then
        echo "[ERROR] WeMM environment missing. Create .venv-wemm and install requirements-wemm.txt"
        exit 1
    fi
    log "Starting WeMM-Embedding-Omni-3B service on $WEMM_PORT"
    ( cd "$PROJECT_DIR" && USE_HUB_KERNELS=NO HF_HUB_DISABLE_PROGRESS_BARS=1 "$WEMM_PY" -u wemm_service.py ) &
    WEMM_PID=$!
    wait_for_port "$WEMM_PORT" "WeMM embedding service"
}

start_index() {
    if "$PY" -c "import socket,sys; s=socket.socket(); sys.exit(0 if s.connect_ex(('127.0.0.1',$INDEX_PORT))==0 else 1)"; then
        log "Async index service already running on $INDEX_PORT"
        return 0
    fi
    log "Starting async index service on $INDEX_PORT"
    ( cd "$PROJECT_DIR" && VRAG_WEMM_URL="http://127.0.0.1:$WEMM_PORT" \
        VRAG_SEARCH_API_URL="http://127.0.0.1:$SEARCH_PORT" \
        "$PY" -u search_engine/index_service.py ) &
    INDEX_PID=$!
    wait_for_port "$INDEX_PORT" "async index service"
}

start_corpus() {
    if "$PY" -c "import socket,sys; s=socket.socket(); sys.exit(0 if s.connect_ex(('127.0.0.1',$CORPUS_PORT))==0 else 1)"; then
        log "Corpus manager already running on $CORPUS_PORT"
        return 0
    fi
    log "Starting corpus management service on $CORPUS_PORT"
    ( cd "$PROJECT_DIR" && VRAG_INDEX_URL="http://127.0.0.1:$INDEX_PORT" \
        VRAG_SEARCH_URL="http://127.0.0.1:$SEARCH_PORT" \
        "$PY" -u search_engine/corpus_api.py ) &
    CORPUS_PID=$!
    wait_for_port "$CORPUS_PORT" "corpus manager"
}

start_ce() {
    if [ "${VRAG_CE_GATE:-1}" = "0" ]; then
        log "Cross-encoder gate disabled (VRAG_CE_GATE=0)"
        return 0
    fi
    if "$PY" -c "import socket,sys; s=socket.socket(); sys.exit(0 if s.connect_ex(('127.0.0.1',$CE_PORT))==0 else 1)"; then
        log "Cross-encoder service already running on $CE_PORT"
        return 0
    fi
    if [ ! -f "$PROJECT_DIR/Qwen3-VL-Reranker-2B/model.safetensors" ]; then
        warn "Qwen3-VL-Reranker-2B weights missing; cross-encoder gate will be unavailable"
        return 0
    fi
    log "Starting Qwen3-VL-Reranker-2B cross-encoder service on $CE_PORT (CPU bf16)"
    ( cd "$PROJECT_DIR" && VRAG_RERANKER_DEVICE=cpu HF_HUB_OFFLINE=1 \
        VRAG_RERANK_PORT="$CE_PORT" "$PY" -u rerank_service.py ) &
    CE_PID=$!
    wait_for_port "$CE_PORT" "cross-encoder service"
}

start_search() {
    start_wemm
    start_ce
    export VRAG_WEMM_URL="${VRAG_WEMM_URL:-http://127.0.0.1:$WEMM_PORT}"
    export VRAG_CE_URL="${VRAG_CE_URL:-http://127.0.0.1:$CE_PORT}"
    export VRAG_EMBED_MODEL="${VRAG_EMBED_MODEL:-WeMM-Embedding-Omni-3B}"
    export VRAG_CORPUS_PATHS="${VRAG_CORPUS_PATHS:-search_engine/corpus/full_index}"
    log "Starting multimodal search API (python=$PY)"
    # Native omnimodal reranking: the WeMM /score endpoint re-encodes each
    # candidate's original media (pixels / waveform / frames + soundtrack).
    # Options: wemm (default) | qwen3vl | none
    export VRAG_RERANK_BACKEND="${VRAG_RERANK_BACKEND:-wemm}"
    export VRAG_RERANKER_CANDIDATES="${VRAG_RERANKER_CANDIDATES:-10}"
    export VRAG_RERANKER_DEVICE="${VRAG_RERANKER_DEVICE:-cpu}"
    "$PY" search_engine/search_engine_api.py &
    SEARCH_PID=$!
    wait_for_port "$SEARCH_PORT" "search API"
}

open_ui() {
    local script=$1
    "$PY" -m streamlit run "$script" --server.port "$UI_PORT" --server.headless true
}

case "${1:-help}" in
    retrieval)
        start_search
        start_index
        start_corpus
        trap 'kill $SEARCH_PID ${WEMM_PID:-} ${INDEX_PID:-} ${CE_PID:-} ${CORPUS_PID:-} 2>/dev/null || true' EXIT
        log "Opening local retrieval UI at http://localhost:$UI_PORT"
        log "Corpus management UI at http://localhost:$CORPUS_PORT"
        open_ui demo/retrieval_app.py
        ;;
    search)
        start_wemm
        start_ce
        start_index
        export VRAG_WEMM_URL="${VRAG_WEMM_URL:-http://127.0.0.1:$WEMM_PORT}"
        export VRAG_CE_URL="${VRAG_CE_URL:-http://127.0.0.1:$CE_PORT}"
        export VRAG_EMBED_MODEL="${VRAG_EMBED_MODEL:-WeMM-Embedding-Omni-3B}"
        export VRAG_CORPUS_PATHS="${VRAG_CORPUS_PATHS:-search_engine/corpus/full_index}"
        "$PY" search_engine/search_engine_api.py &
        SEARCH_PID=$!
        trap 'kill $SEARCH_PID ${WEMM_PID:-} ${INDEX_PID:-} ${CE_PID:-} 2>/dev/null || true' EXIT
        wait "$SEARCH_PID" || true
        ;;
    vimrag)
        if [ -z "$DASHSCOPE_API_KEY" ]; then
            warn "DASHSCOPE_API_KEY is not set; VimRAG needs it (can also be set in the Streamlit sidebar)"
        fi
        start_search
        trap 'kill $SEARCH_PID ${WEMM_PID:-} ${CE_PID:-} 2>/dev/null || true' EXIT
        open_ui demo/vimrag_app.py
        ;;
    vrag)
        if ! command -v vllm >/dev/null 2>&1; then
            echo "[ERROR] vllm is not installed. Install it first or use 'vimrag'."
            exit 1
        fi
        start_search
        vllm serve autumncc/Qwen2.5-VL-7B-VRAG \
            --port 8002 --host 0.0.0.0 \
            --limit-mm-per-prompt image=10 \
            --served-model-name Qwen/Qwen2.5-VL-7B-Instruct &
        VLLM_PID=$!
        trap 'kill $SEARCH_PID $VLLM_PID ${WEMM_PID:-} ${CE_PID:-} 2>/dev/null || true' EXIT
        warn "Waiting ~2 minutes for vLLM to load the 7B model ..."
        wait_for_port 8002 "vLLM"
        open_ui demo/app.py
        ;;
    build-video)
        "$PY" search_engine/build_index.py video "${@:2}"
        ;;
    build-image)
        "$PY" search_engine/build_index.py image "${@:2}"
        ;;
    warmup)
        start_wemm
        VRAG_WEMM_URL="${VRAG_WEMM_URL:-http://127.0.0.1:$WEMM_PORT}" \
            "$PY" search_engine/warmup_rerank.py "${@:2}"
        ;;
    build-async)
        start_wemm
        start_index
        VRAG_INDEX_URL="http://127.0.0.1:$INDEX_PORT" \
            "$PY" search_engine/index_job.py submit "${@:2}"
        ;;
    ce-status)
        "$PY" -c "import json,urllib.request;print(json.dumps(json.load(urllib.request.urlopen('http://127.0.0.1:$CE_PORT/health',timeout=5)),ensure_ascii=False,indent=2))"
        ;;
    index-status)
        if [ $# -ge 2 ]; then
            VRAG_INDEX_URL="http://127.0.0.1:$INDEX_PORT" "$PY" search_engine/index_job.py "${@:2}"
        else
            VRAG_INDEX_URL="http://127.0.0.1:$INDEX_PORT" "$PY" search_engine/index_job.py list
        fi
        ;;
    help|--help|-h|*)
        cat <<'EOF'
VRAG launcher

Commands:
  retrieval     Local search UI + API (no API key needed)
  search        Search API only
  vimrag        VimRAG agent UI (DASHSCOPE_API_KEY required)
  vrag          VRAG local-model UI (vLLM + large GPU required)
  build-video   Build video FAISS index (extra args passed through)
  build-image   Build image FAISS index
  build-async   Enqueue an async incremental build (add --watch to follow)
  index-status  List jobs / status <id> / watch <id> / cancel <id>
  warmup        Pre-encode native media into the WeMM /score cache (fast rerank)
  ce-status     Health of the Qwen3-VL-Reranker cross-encoder gate service
  help          Show this help

Cross-encoder relevance gate (port 8015, CPU bfloat16):
  VRAG_CE_GATE=0        disable stage-3 relevance judgement
  VRAG_CE_FAST=0        always wait for cross-encoder scores (~3s per candidate)
  VRAG_CE_MIN_SCORE     relevance floor for cross-encoder probability (default 0.48)
  VRAG_CE_TOP_N         candidates sent to the cross-encoder (default 5)
  VRAG_WAIT_SECONDS     seconds to wait for service startup (default 120)

Examples:
  ./run_demo.sh retrieval
  ./run_demo.sh build-async --watch
  ./run_demo.sh index-status list
  ./run_demo.sh build-video --force --bs 1
  PYTHON=/path/to/python ./run_demo.sh retrieval
EOF
        ;;
esac
