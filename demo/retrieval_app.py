"""Local multimodal retrieval UI (no API key required).

    streamlit run demo/retrieval_app.py

Searches chunk-level text / table / image / audio / video index and shows
source name, location, hyperlink to the original file and inline players.

UX notes:
  * The search box lives inside ``st.form`` so pressing Enter submits the
    form exactly like clicking the 检索 button.
  * Form + results live inside a single ``@st.fragment``. Interacting with
    them only reruns that fragment, so the header, sidebar and health panel
    stay put instead of the whole page flashing.
  * Every retrieval knob is exposed in the sidebar and sent per request via
    ``options``; no service restart needed, no global state mutation.
"""

from __future__ import annotations

import html
import os
import sys
import time
from pathlib import Path

import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="VRAG 多模态检索", page_icon="🔍", layout="wide")

st.markdown(
    """
    <style>
      .stApp { background: #f7f8fa; }
      .block-container { max-width: 1100px; }
      .hit-card { border: 1px solid #e5e7eb; border-radius: 12px; padding: 16px;
                  margin-bottom: 14px; background: #fff; }
      .score { color: #2563eb; font-weight: 700; font-size: 1.05rem; }
      .meta { color: #6b7280; font-size: 0.84rem; word-break: break-all; }
      .loc { color: #b45309; font-size: 0.84rem; font-weight: 600; }
      a { color: #2563eb; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🔍 VRAG 多模态资料检索")
st.caption("文本 · 表格 · 图像 · 音频 · 视频，统一片段级语义检索，命中即定位原文并播放")
st.caption("检索框回车 = 点击「检索」；表单与结果位于独立 fragment，交互只局部刷新结果区，"
          "页面标题、侧栏参数与服务状态不重载。")

# Initial values for every sidebar control. Server-side knobs are refined at
# runtime by /health.defaults so the reset button restores exactly what this
# running service was configured with, not a hard-coded guess.
UI_DEFAULTS = {
    "api_url": os.environ.get("VRAG_SEARCH_URL", "http://localhost:8001/search"),
    "top_k": 5, "modality": "全部", "preview_len": 240, "show_full": True,
}
FALLBACK_DEFAULTS = {
    "hybrid": True, "retrieve_top": 25, "rrf_k": 60, "hub_penalty": 0.15,
    "bm25_min_score": 2.0, "bm25_rel_cut": 0.35, "reranker_top_k": 10,
    "relevance_gate": True, "min_score": 0.49, "min_margin": 0.0,
    "ce_gate": True, "ce_min_score": 0.48, "ce_top_n": 5,
}

with st.sidebar:
    st.header("配置")
    if "cfg_api_url" not in st.session_state:
        st.session_state["cfg_api_url"] = UI_DEFAULTS["api_url"]
    api_url = st.text_input("检索服务地址", key="cfg_api_url")
    base_url = api_url.rsplit("/", 1)[0]

    def browser_media_base(server_base: str) -> str:
        """Rewrite loopback media links to the browser-visible host.

        The Streamlit server talks to the API via localhost, but when the page
        is opened from another LAN machine the browser must load /media from
        this machine's LAN address, not its own localhost.
        """
        try:
            headers = st.context.headers or {}
            host = headers.get("Host") or headers.get("host") or ""
        except Exception:
            host = ""
        if not host:
            return server_base
        from urllib.parse import urlparse, urlunparse

        parsed = urlparse(server_base)
        hostname = host.rsplit(":", 1)[0] if host.count(":") == 1 else host
        if parsed.hostname in ("localhost", "127.0.0.1") and hostname not in ("", "localhost", "127.0.0.1"):
            netloc = f"{hostname}:{parsed.port}" if parsed.port else hostname
            return urlunparse(parsed._replace(netloc=netloc))
        return server_base

    media_base_url = browser_media_base(base_url)
    health: dict = {}
    try:
        health = requests.get(base_url + "/health", timeout=3).json()
        st.success(f"服务正常 · {health['indexed_vectors']} 个片段")
        backend = health.get("rerank_backend")
        if backend == "wemm":
            st.info("已启用 WeMM 原生多模态精排（图像 / 波形 / 画面+原声）")
        elif health.get("reranker"):
            st.info(f"已启用精排：{backend}")
        if health.get("ce_gate"):
            st.info(f"交叉编码相关性门：Qwen3-VL-Reranker-2B，阈值 {health.get('ce_min_score')}")
    except Exception:
        st.error("检索服务未启动（先运行 python search_engine/search_engine_api.py）")

    defaults = {**UI_DEFAULTS, **FALLBACK_DEFAULTS, **(health.get("defaults") or {})}

    def cfg(key: str, widget, **kwargs):
        """Sidebar widget with a resettable session-state key."""
        state_key = "cfg_" + key
        if state_key not in st.session_state:
            st.session_state[state_key] = defaults[key]
        return widget(kwargs.pop("label"), key=state_key, **kwargs)

    st.subheader("结果")
    top_k = cfg("top_k", st.slider, label="返回条数", min_value=1, max_value=20, step=1)
    modality = cfg("modality", st.selectbox, label="只看模态",
                   options=["全部", "video", "audio", "image", "table", "text"])
    preview_len = cfg("preview_len", st.slider, label="摘要长度",
                       min_value=80, max_value=600, step=40)
    show_full = cfg("show_full", st.checkbox, label="展开文本/表格正文")

    st.subheader("召回")
    hybrid = cfg("hybrid", st.checkbox, label="混合召回（BM25 + 稠密 + RRF）")
    retrieve_top = cfg("retrieve_top", st.slider, label="每路候选数", min_value=5,
                       max_value=60, step=1)
    reranker_top_k = cfg("reranker_top_k", st.slider, label="精排候选池", min_value=1,
                         max_value=30, step=1)
    hub_penalty = cfg("hub_penalty", st.slider, label="Hubness 校准", min_value=0.0,
                      max_value=0.5, step=0.01)

    with st.expander("高级：RRF / BM25"):
        rrf_k = cfg("rrf_k", st.number_input, label="RRF 常数 k", min_value=10,
                    max_value=200, step=10)
        bm25_min_score = cfg("bm25_min_score", st.number_input, label="BM25 绝对下限",
                             min_value=0.0, max_value=20.0, step=0.5)
        bm25_rel_cut = cfg("bm25_rel_cut", st.slider, label="BM25 相对截断",
                           min_value=0.0, max_value=1.0, step=0.05)

    st.subheader("相关性判定")
    st.caption("CE 门开启时由交叉编码判定拒答，cosine 阈值仅在 CE 缓存冷降级时生效。")
    relevance_gate = cfg("relevance_gate", st.checkbox, label="启用 cosine 相关性门")
    min_score = cfg("min_score", st.slider, label="cosine 下限", min_value=0.0,
                    max_value=0.9, step=0.01)
    with st.expander("高级：分差 / 交叉编码"):
        min_margin = cfg("min_margin", st.slider, label="top1–top2 最小分差",
                         min_value=0.0, max_value=0.3, step=0.01)
        ce_gate = cfg("ce_gate", st.checkbox, label="启用 CE 相关性门")
        ce_min_score = cfg("ce_min_score", st.slider, label="CE 概率下限",
                            min_value=0.0, max_value=1.0, step=0.01)
        ce_top_n = cfg("ce_top_n", st.slider, label="送交 CE 的候选数", min_value=1,
                       max_value=20, step=1)

    st.divider()

    def restore_initial() -> None:
        """Restore every sidebar knob plus the query box and cached results."""
        # Assign (not delete): widgets are already instantiated at this point,
        # and Streamlit only permits changing widget state from a callback.
        for key, value in defaults.items():
            st.session_state["cfg_" + key] = value
        st.session_state["vrag_query"] = ""
        st.session_state.pop("vrag_last", None)

    st.button("↺ 恢复初始设置", on_click=restore_initial, use_container_width=True)
    st.caption("复原左侧全部参数（服务地址、结果显示、召回、相关性判定）；检索旋钮取自 "
               "`/health.defaults`，同时清空输入框与上次检索结果。")

options = {
    "hybrid": hybrid,
    "retrieve_top": int(retrieve_top),
    "reranker_top_k": int(reranker_top_k),
    "hub_penalty": float(hub_penalty),
    "rrf_k": int(rrf_k),
    "bm25_min_score": float(bm25_min_score),
    "bm25_rel_cut": float(bm25_rel_cut),
    "relevance_gate": relevance_gate,
    "min_score": float(min_score),
    "min_margin": float(min_margin),
    "ce_gate": ce_gate,
    "ce_min_score": float(ce_min_score),
    "ce_top_n": int(ce_top_n),
}

examples = ["Qwen3 Max 大模型", "通义千问开源模型", "数据中心安全服务"]


def location_text(loc: dict) -> str:
    if not loc:
        return "整份文件"
    if "start" in loc and "end" in loc:
        suffix = "（时间点为估算）" if loc.get("timestamp_estimated") else ""
        return f"时间 {float(loc['start']):.1f}s – {float(loc['end']):.1f}s{suffix}"
    if "row_start" in loc:
        return f"第 {loc['row_start']} – {loc['row_end']} 行"
    if "char_start" in loc:
        return f"字符 {loc['char_start']} – {loc['char_end']}"
    if "page" in loc:
        return f"第 {loc['page']} 页"
    return str(loc)


def render_results(bucket: dict, *, base_url: str, modality: str,
                   preview_len: int, show_full: bool) -> None:
    if bucket.get("status") == "no_match":
        st.warning(bucket.get("message") or "未在资料库中检索到与问题相关的内容。")
        st.caption("当前资料库未包含能回答该问题的内容；可换一种问法、补充具体关键词，"
                  "或在左侧放宽 cosine / CE 阈值、关闭相关性门。")
        return
    results = bucket.get("results", [])
    shown = 0
    for hit in results:
        item = hit["data"]
        if modality != "全部" and item.get("type") != modality:
            continue
        shown += 1
        score = float(hit.get("score", 0.0))
        source = html.escape(str(item.get("source_name", item.get("file_path", ""))))
        loc = html.escape(location_text(item.get("location", {})))
        uri = str(item.get("source_uri") or item.get("source_path") or "")
        if uri.startswith("/media/"):
            uri = base_url + uri
        anchor = ""
        if item.get("start") is not None:
            anchor = f"#t={float(item['start']):.2f}"
        href = html.escape(uri + anchor)
        preview = html.escape(str(item.get("preview") or item.get("content", ""))[:preview_len])
        ce = hit.get("ce_score")
        ce_txt = f" · CE {float(ce):.3f}" if ce is not None else ""

        with st.container():
            st.markdown(
                f'<div class="hit-card">'
                f'<div><span class="score">#{shown} · {item.get("type", "?")} · {score:.4f}{ce_txt}</span>'
                f' &nbsp; <span class="loc">📍 {source} · {loc}</span></div>'
                f'<div class="meta">{preview}</div>'
                f'<div class="meta"><a href="{href}" target="_blank">🔗 打开原始语料</a>'
                f' &nbsp; {html.escape(str(item.get("source_path", "")))}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            media_src = html.escape(uri + anchor)
            if item.get("type") == "image":
                # Load via the API /media proxy (not a local filesystem path),
                # so the UI also works when it runs on another machine.
                st.image(uri, use_container_width=True)
            elif item.get("type") == "video":
                st.markdown(
                    f'<video controls preload="metadata" width="100%" src="{media_src}"></video>',
                    unsafe_allow_html=True,
                )
            elif item.get("type") == "audio":
                st.markdown(
                    f'<audio controls preload="metadata" src="{media_src}"></audio>',
                    unsafe_allow_html=True,
                )
            elif item.get("type") in ("text", "table") and show_full and item.get("content"):
                st.caption(item["content"][:600])
    if shown == 0:
        st.info("当前筛选条件下没有结果，试试“全部”模态，或放宽左侧阈值。")


@st.fragment
def search_panel(api_url: str, base_url: str, options: dict, top_k: int,
                 modality: str, preview_len: int, show_full: bool) -> None:
    """Form + results in one fragment: Enter or button triggers a local rerun."""
    st.write("示例：" + " · ".join(f"`{q}`" for q in examples))
    # Streamlit >=1.37: enter_to_submit makes Enter inside the form
    # equivalent to clicking the first form_submit_button.
    with st.form("vrag_search_form", clear_on_submit=False, enter_to_submit=True):
        query = st.text_input("输入自然语言问题（回车即可检索）",
                              placeholder="例如：视频里介绍了哪些模型？",
                              key="vrag_query")
        submitted = st.form_submit_button("检索", type="primary")

    if submitted and query.strip():
        payload_req = {"queries": [query.strip()], "top_k": top_k, "options": options}
        with st.spinner("语义检索中…"):
            t0 = time.time()
            try:
                resp = requests.post(api_url, json=payload_req, timeout=180)
                resp.raise_for_status()
                payload = resp.json()
            except Exception as exc:
                st.error(f"检索失败：{exc}")
                st.session_state.pop("vrag_last", None)
                return
            elapsed = (time.time() - t0) * 1000
        st.session_state["vrag_last"] = {
            "query": query.strip(), "bucket": payload["results"][0],
            "elapsed": elapsed, "at": time.strftime("%H:%M:%S"),
        }

    cached = st.session_state.get("vrag_last")
    if not cached:
        st.caption("输入问题后按回车或点击「检索」；下方结果区会局部刷新，页面不重载。")
        return

    bucket = cached["bucket"]
    ce_knob = (f"CE ≥ {options['ce_min_score']:.2f}" if options["ce_gate"]
               else "CE 门关闭")
    info = (
        f"「{cached['query']}」 · {cached['elapsed']:.0f} ms · {cached['at']} · "
        f"top_k {top_k} · cosine ≥ {options['min_score']:.2f} · {ce_knob}"
        + (f" · 门：{bucket.get('gate', 'n/a')}" if bucket.get("gate") else "")
        + " · 仅结果区局部刷新"
    )
    st.caption(info)
    if st.button("清空结果", key="vrag_clear"):
        st.session_state.pop("vrag_last", None)
        st.rerun(scope="fragment")
    render_results(bucket, base_url=base_url, modality=modality,
                   preview_len=preview_len, show_full=show_full)


search_panel(api_url, media_base_url, options, top_k, modality, preview_len, show_full)
