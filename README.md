

# <div align="center">✨Moving Towards Next-Generation RAG via Multi-Modal Agentic Reinforcement Learning</div>

<div align="center">
<p><strong>A Multi-Turn Multi-Modal Agent Training Framework</strong></p>
<a href="https://arxiv.org/pdf/2602.12735v1" target="_blank"><img src=https://img.shields.io/badge/arXiv-paper_VimRAG-red></a>
<a href="https://arxiv.org/pdf/2505.22019" target="_blank"><img src=https://img.shields.io/badge/arXiv-paper_VRAG-red></a>
<br>
<a href="https://huggingface.co/collections/Alibaba-NLP/vrag" target="_blank"><img src=https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-VRAG_Collection-blue></a>
<a href="https://huggingface.co/Qiuchen-Wang/Qwen2.5-VL-7B-VRAG" target="_blank"><img src=https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-VRAG_Model-blue></a>
<br>
<a href="https://huggingface.co/datasets/Qiuchen-Wang/ViDoSeek" target="_blank"><img src=https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-ViDoSeek_Benchmark-blue></a>
<a href="https://huggingface.co/datasets/Alibaba-NLP/xvbench" target="_blank"><img src=https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-XVBench_Benchmark-blue></a>
<br>
<a href="https://www.modelscope.cn/collections/iic/VRAG" target="_blank"><img src=https://img.shields.io/badge/ModelScope-VRAG_Collection-624aff?logo=modelscope></a>
<a href="https://www.modelscope.cn/models/iic/Qwen2.5-VL-7B-VRAG" target="_blank"><img src=https://img.shields.io/badge/ModelScope-VRAG_Model-624aff?logo=modelscope></a>
<a href="https://www.modelscope.cn/datasets/iic/ViDoSeek" target="_blank"><img src=https://img.shields.io/badge/ModelScope-ViDoSeek_Benchmark-624aff?logo=modelscope></a>
<!-- <a href="https://huggingface.co/datasets/Alibaba-NLP/xvbench" target="_blank"><img src=https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-XVBench_Benchmark-blue></a> -->
</div>

---

<div align="center">
<p align="center">
  <img src="assets/compare.png" width="90%" height="100%" />
</p>
</div>

---

## 📑 Table of Contents

- [✨Moving Towards Next-Generation RAG via Multi-Modal Agentic Reinforcement Learning](#moving-towards-next-generation-rag-via-multi-modal-agentic-reinforcement-learning)
  - [📑 Table of Contents](#-table-of-contents)
  - [🔥 News](#-news)
  - [🚀 Overview \& New Feature](#-overview--new-feature)
  - [⚙️ Dependencies](#️-dependencies)
  - [🚀 Quick Start](#-quick-start)
    - [One-Command Launch](#one-command-launch)
  - [🔍 Build Your Own Retriever](#-build-your-own-retriever)
    - [Step 1: Prepare Corpus](#step-1-prepare-corpus)
    - [Step 2: Build Index](#step-2-build-index)
    - [Step 3: Start Search Engine API](#step-3-start-search-engine-api)
  - [💻 Run Demo](#-run-demo)
    - [VimRAG Demo (Recommended)](#vimrag-demo-recommended)
    - [VRAG Demo (Local Model)](#vrag-demo-local-model)
  - [⚙️ Model Training](#️-model-training)
    - [VRAG-RL](#vrag-rl)
    - [VimRAG](#vimrag)
  - [📁 Project Structure](#-project-structure)
  - [🙏 Acknowledgments](#-acknowledgments)
  - [📝 Citation](#-citation)
  - [🔗 Related Projects](#-related-projects)

---

## 🔥 News

- ⏳ The project is still under ongoing development, and the training code of VimRAG will be available after being reviewed by the company.
- 🎉 We have released the report of the **VimRAG**.
- 🎉 We have released the retriever based on FAISS, enabling retrieval with [GVE embedding](https://huggingface.co/Alibaba-NLP/GVE-7B) and [Qwen3-VL-Embedding](https://github.com/QwenLM/Qwen3-VL-Embedding).
- 🎉 We have released the demo of **VRAG-RL**, allowing you to customize your own VRAG.
- 🎉 Our framework integrates SOTA visual embedding models, enabling you to create your own retriever.

---

## 🚀 Overview & New Feature

- We introduce **VimRAG**, a novel framework tailored for multimodal Retrieval-Augmented Reasoning across text, images, and videos.
- We propose the Multimodal Memory Graph and Graph-Guided Policy Optimization, modeling the reasoning process as a dynamic directed acyclic graph, and by pruning memory nodes associated with redundant actions, GGPO enables fine-grained credit assignment and accelerates training convergence.
- We introduce **VRAG**, a purely visual RAG agent that enables VLMs to progressively gather information from a coarse-grained to a fine-grained perspective.
- We have released the **training framework** of VRAG-RL, a novel multi-turn and multimodal training framework with strong extensibility, capable of supporting training with various tools.



## ⚙️ Dependencies
```bash
# Create environment
conda create -n vrag python=3.10
# Clone project
git clone https://github.com/alibaba-nlp/VRAG.git
cd VRAG
# Install dependencies for demo and retriever
pip install -r requirements.txt
```

## 🚀 Quick Start

**Please refer to `run_demo.sh` to quickly start the demo.** Below is a step-by-step guide to help you run the demo on our example data.

### One-Command Launch

```bash
# VimRAG (API-based, recommended for quick start)
export DASHSCOPE_API_KEY=your_api_key
./run_demo.sh vimrag
# VRAG (Local model, requires A100 80G)
./run_demo.sh vrag
# Search engine only
./run_demo.sh search
```

---

## 🌐 当前默认：WeMM-Embedding-Omni-3B 原生全模态检索

音频不再先转写再嵌入：系统用微信视觉团队的 **WeMM-Embedding-Omni-3B** 原生编码文本、表格文本、图像、**音频波形**和**带原声视频**，全部映射到同一个 2048 维向量空间。Qwen3-VL-Embedding-2B 与 Qwen3-VL-Reranker-2B 的链路保留作回滚/精排。

架构（本地服务）：

| 端口 | 服务 | 说明 |
|---|---|---|
| 8013 | `wemm_service.py` | 独立 venv（transformers 5.11.0），/embed 原生全模态嵌入 + /score 原生多模态打分 |
| 8001 | `search_engine_api.py` | FAISS 召回 + WeMM 原生多模态精排 + `/media` 静态资源 |
| 8014 | `search_engine/index_service.py` | 异步增量索引构建（可选） |
| 8015 | `rerank_service.py` | Qwen3-VL-Reranker-2B 交叉编码相关性门（CPU bf16） |
| 8501 | `demo/retrieval_app.py` | 命中卡片、原文超链接、音视频播放器 |

```bash
# 1) 独立环境（一次）
python -m venv --system-site-packages .venv-wemm
.venv-wemm/Scripts/python.exe -m pip install -r requirements-wemm.txt

# 2) 全量重建索引（文本/表格/图像/音频/带声视频）
python search_engine/build_all_index.py \
  --input search_engine/corpus/full --output search_engine/corpus/full_index \
  --model WeMM-Embedding-Omni-3B --asr-model small --window 10 --bs 1

# 3) 一键启动（自动拉起 8013 嵌入服务 + 8001 API + 8501 UI）
./run_demo.sh retrieval
```

实现细节：嵌入时图像/视频会生成 512px 的副本放在 `full_index/.chunks/`，原始高分文件仍用于超链接和播放；命中结果里的 `source_uri` 始终指向原文件。

### 两阶段检索：召回 + WeMM 原生多模态精排

WeMM-Embedding-Omni 是双塔嵌入模型，官方打分范式就是「query 与文档各自编码 → cosine 相似度」（`encoder.similarity`），没有单独的 reranker 权重。因此第二阶段不再是 Qwen3-VL-Reranker 的文本交叉编码，而是：

1. FAISS 用 2048 维索引召回 `VRAG_RERANKER_CANDIDATES`（默认 3）个候选；
2. 8013 服务的 `/score` 把 query 与**每个候选的原始媒体**重新编码：图像用 1024px 高保真副本、音频用波形片段、视频用画面 + 原声（`use_audio_in_video=True`）、文本/表格用正文；
3. 返回 cosine 分数作为 `score` / `rerank_score`，并带 `rerank_backend` 标记。

图像/音频/视频候选不再退化成转写文本，分数与召回分数在同一 WeMM 空间、尺度可比。服务带向量 LRU 缓存，重复候选不重复编码；模型自带 `logit_scale=3.96875`（exp≈53），可用 `VRAG_RERANK_LOGIT_SCALE=1` 把分数缩放到 logits 空间。

第三阶段是 8015 的交叉编码相关性门（见下文「检索质量」），只判定与剔除、不改动上面的 cosine 排序；召回与精排始终使用原生媒体，交叉编码只读取片段的文字证据。

切换后端：

```bash
VRAG_RERANK_BACKEND=wemm      # 默认，WeMM 原生多模态打分
VRAG_RERANK_BACKEND=qwen3vl   # Qwen3-VL-Reranker-2B 交叉编码（旧链路）
VRAG_RERANK_BACKEND=none      # 纯向量检索
```

首次遇到某个媒体片段需要现场编码（约 10 秒）。服务带 256 条内存 LRU + **磁盘向量缓存**（`full_index/.vector_cache/`，按内容指纹索引），命中后精排亚秒级；**服务重启不再丢失缓存**，重复预热会自动跳过已缓存条目。可主动预热全部片段：

```bash
./run_demo.sh warmup
# 等价于 python search_engine/warmup_rerank.py --index search_engine/corpus/full_index
```

`/health` 会返回 `scoring`、`logit_scale`、`cache`、`disk_cache`、`cache_stats`、`scheduler` 和 `warmup` 进度；`/score` 也支持 `apply_logit_scale`（或 `VRAG_RERANK_LOGIT_SCALE=1`）把 cosine 缩放为训练时的 logits 尺度。

### 异步索引构建（不干扰在线检索）

原先构建（切分 → ASR → 原生媒体编码 → FAISS → 精排预热）是同步 CLI，约 9 分钟且和查询抢同一个模型锁。现在拆成独立任务服务：

| 端口 | 服务 | 说明 |
|---|---|---|
| 8014 | `search_engine/index_service.py` | 接收 job，后台单 worker 串行执行全链路，带进度/日志/取消 |

```bash
# 提交后立即返回 job_id，不阻塞终端、不阻塞检索
./run_demo.sh build-async
./run_demo.sh build-async --watch          # 跟随进度直到完成
./run_demo.sh index-status list
./run_demo.sh index-status status <job_id>
./run_demo.sh index-status cancel <job_id>

# 等价 HTTP
curl -X POST http://127.0.0.1:8014/jobs -H 'Content-Type: application/json' \
  -d '{"input":"search_engine/corpus/all","output":"search_engine/corpus/full_index"}'
curl http://127.0.0.1:8014/jobs/<job_id>
```

`./run_demo.sh retrieval` / `search` 会自动拉起 8014。关键设计：

1. **增量构建**：`chunks.jsonl` 已存在则复用；FAISS 按 `uid` 去重，只编码新增片段；`--force` 才全量重建。
2. **查询优先调度**：8013 用单一推理门（单卡只有一份 3B 模型），`/score` 与 query 编码为 `high`，构建/预热为 `low`；低优先级任务发现高优先级等待时主动让行，最坏只需等当前一条媒体编码完。
3. **持久化向量缓存**：构建产出的向量落盘，服务重启后 warmup 秒级跳过；缓存 key 含文件 size/mtime，媒体更新自动失效。
4. **零停机热加载**：构建只写磁盘，完成后调用 `POST 8001 /admin/reload` 原子替换内存索引；在途查询仍持有旧 engine 对象，不中断。

`GET 8014/jobs/<id>` 返回 `stage`（ingest / embedding / warmup / reload）、`done/total`、`failed`、`vectors`、`elapsed` 和日志尾部。job 状态落盘在 `search_engine/corpus/.index_jobs/`；持久向量缓存落盘在 `full_index/.vector_cache/`（两者均已在 `.gitignore` 中）。

本机实测（52 个片段、单张 8G GPU）：

| 场景 | 优化前 | 优化后 |
|---|---|---|
| 服务重启后预热全部片段 | 约 8 分 53 秒（内存缓存清零） | 48 条命中磁盘缓存跳过，仅重编码 4 条 ≈ 36 秒 |
| 构建/预热进行中的查询 | 29–46 秒（抢同一把锁） | 0.01–0.07 秒（构建让行，未缓存候选降级为 FAISS 顺序并后台补编码） |
| 缓存全热后的查询 | 0.3–0.5 秒 | 0.01–0.07 秒 |
| 构建任务本身 | 同步 CLI 阻塞终端 | 提交即返回 `job_id`，完成后自动 `/admin/reload` |

`rerank_backend` 会标明当前是否处于预热降级态：`WeMM-Embedding-Omni-3B (native media)` 或 `... (warming, FAISS order)`；`VRAG_RERANK_FAST=0` 可关闭快路径回到"必须原生打分"的行为。

### 检索质量：混合召回 + hubness 校准 + 交叉编码相关性门

纯双塔检索有两个固有缺陷：**任何查询都会返回 top_k 个"最近邻"**（问"怎么做红烧肉"也会凑 5 张发布会截图），以及高维空间的 **hubness**（少数 `aliyun4_*.jpg` 反复成为无关查询的 top1）。更根本的是 cosine 只能表示"语义相近"，**判断不了"是否真的回答了问题"**。按 2025–2026 的主流做法改造为四层：

1. **混合召回**：`search_engine/sparse_index.py` 实现字符 bigram BM25（中文无需分词，ASCII 词/数字原样保留），与 dense 向量路用 **RRF(k=60)** 按排名融合，再送 WeMM 原生媒体精排。BM25 对专有名词、奖项名、数字等稀有 token 的精确匹配补上 dense 的盲区。
2. **hubness 去中心化**：预计算每个片段与语料中心的 cosine，召回排序时减去 `λ·hub[d]`（近似 CVPR 2025 NeighborRetr 的"去中心化相似度" / ACM MM 2025 Sinkhorn 归一化思路），压低"万能邻居"。
3. **相关性门 / 拒答**：对精排后的最终分数设标定过的 relevance floor，不达标返回空结果 + `status: no_match`，而不是硬凑结果。阈值在含 no-answer 问题的标注集上扫描得到（relevance floor / abstention 的标准做法）；换 embedding 模型、reranker 或语料后需重新标定。
4. **交叉编码相关性判定（8015）**：本地 `Qwen3-VL-Reranker-2B` 以 CPU bfloat16 常驻，对精排后的 top-5 候选做 query–document 交互，输出 sigmoid 相关性概率。它**只做判定与剔除，不参与排序**——离线 A/B 显示用它重排会把正确秒段 top1 从 14/14 掉到 11/14（视觉类问题会被通用截图截胡），而用作 gate 则更准。低于 `VRAG_CE_MIN_SCORE` 的候选直接不返回，保证每条结果都"搭边"。

服务端口新增 8015（`rerank_service.py`）。`VRAG_CE_FAST=1`（默认）时缓存未命中返回 `deferred`，查询立即降级到第 3 层的 cosine 门，后台线程补算并落盘到 `full_index/.ce_cache/`；**首次查询不受影响（约 0.04s），重复/常见查询命中缓存后由交叉编码把关**。CPU 上约 3 秒/候选，`VRAG_CE_TOP_N=5` 时一次补热约 15 秒。`VRAG_CE_FAST=0` 可强制同步等待。

`POST /search` 的返回新增 `status` 字段；未命中时：

```json
{"results": [], "data": [], "status": "no_match",
 "message": "未在资料库中检索到与问题相关的内容，请换一种问法或补充关键词。",
 "gate": {"top_score": 0.1998, "min_score": 0.49}}
```

UI 会显示明确提示而不是"没有结果"；`vrag_ret` 模式下返回 `[[]]`。

**请求级参数覆盖**：`POST /search` 支持 `options` 对象（字段见 `SearchOptions`，如 `hybrid` / `retrieve_top` / `reranker_top_k` / `min_score` / `ce_gate` / `ce_min_score` / `ce_top_n`），
只作用于该次请求、用 `RLock` 串行化并在结束后恢复服务默认，不影响其他并发查询；`GET /health` 的 `defaults` 字段给出全部默认值供 UI 初始化。
因此左侧栏参数可实时生效，无需改环境变量或重启服务。注意 CE 门开启时由交叉编码判定拒答，cosine 阈值只在 CE 缓存冷降级时生效。

**UI 交互**：`demo/retrieval_app.py` 把检索框与结果放进 `st.form` + `@st.fragment`；
`enter_to_submit=True` 使回车等同点击「检索」，fragment 保证只有结果区重绘，标题、侧栏和服务状态不重载；
检索结果缓存在 `st.session_state["vrag_last"]`，局部重跑不会丢结果。
侧栏最下边的「↺ 恢复初始设置」通过 `on_click` 回调把全部 18 个 `cfg_*` 参数复原（服务地址、结果显示项、召回、相关性判定；检索旋钮取自 `/health.defaults`），并清空输入框与上次结果。

| 环境变量 | 默认 | 作用 |
|---|---|---|
| `VRAG_HYBRID` | `1` | 关闭则回到纯 dense 召回 |
| `VRAG_RRF_K` | `60` | RRF 排名常数（Elasticsearch 默认，无需调） |
| `VRAG_RETRIEVE_TOP` | `25` | 两路各自召回的候选数 |
| `VRAG_BM25_MIN_SCORE` / `VRAG_BM25_REL_CUT` | `2.0` / `0.35` | 过滤弱 bigram 巧合，避免噪声进入融合 |
| `VRAG_HUB_PENALTY` | `0.15` | 中心性惩罚系数，`0` 关闭 |
| `VRAG_RELEVANCE_GATE` | `1` | 关闭则恢复"永远返回 top_k" |
| `VRAG_MIN_SCORE` | `0.49` | 第 3 层 cosine 相关性下限（CE 降级时使用） |
| `VRAG_MIN_MARGIN` | `0.0` | 可选：top1 与 top2 的最小分差 |
| `VRAG_CE_GATE` | `1` | 关闭则只用 cosine 门 |
| `VRAG_CE_FAST` | `1` | 缓存冷时降级而非阻塞；`0` 强制同步打分 |
| `VRAG_CE_MIN_SCORE` | `0.48` | 交叉编码相关性概率下限（标定最优） |
| `VRAG_CE_TOP_N` | `5` | 送交交叉编码的候选数（约 3 秒/条，CPU） |
| `VRAG_CE_TEXT_LIMIT` | `160` | 判定文本截断长度，越长越慢 |
| `VRAG_RERANKER_DTYPE` | `bfloat16` | CPU 上 fp32 会 OOM；可设 `float32`/`float16` |
| `VRAG_DOC_INSTRUCTION` | `Represent this content for retrieval.` | WeMM 官方任务指令前缀（文档侧，受保护前缀） |
| `VRAG_QUERY_INSTRUCTION` | 跟随文档侧 | 查询侧指令；未设置时与文档侧保持一致 |
| `VRAG_INSTRUCTION` | `1` | `run_demo.sh` 开关；设 `0` 恢复无指令基线 |
| `VRAG_SCORE_DEFER_WARMUP` | `1` | 自动后台补 `/score` 缓存；设 `0` 完全关闭 |
| `VRAG_SCORE_WARM_VIDEO` | `0` | 自动补热是否包含视频。**默认关**：单 GPU 单推理门下视频前向可达数分钟，会阻塞实时查询；如需预热，在无流量时执行 `python search_engine/warmup_rerank.py --allow-video` |

**关于官方 instruction**：arXiv 2612.15097 说明训练数据是「指令引导的源-目标配对」结构，
本地 `processing_wemm_embedding.py` 的 `encode(..., instruction=...)` 把它作为**受保护前缀**
注入输入序列（超长裁剪优先保留），但 `config_sentence_transformers.json` 的 `prompts` 为空——
官方不预设模板，留给使用方按任务 A/B。`tools/ab_instruction.py` 用 14 条视频独有查询 + 2 条负例
做了四组影子实验（纯 cosine，不动线上索引）：

| 组 | top1 正确秒段 | Recall@5 | 正负例分差 |
|---|---|---|---|
| A 无指令（原基线） | 11/14 | 14/14 | 0.2335 |
| B 仅查询侧指令 | 12/14 | 14/14 | 0.2099 |
| **C 双端通用指令（已采用）** | **13/14** | **14/14** | **0.2227** |
| D 查询侧意图 + 视频专属指令 | 13/14 | 14/14 | 0.1906 |

C 组 top1 +2 且分差几乎不损失，实现也最简单：文档与查询用同一条指令，
向量缓存键包含指令，因此各组向量天然隔离、不会污染基线。启用后重建 58 条索引**全部命中磁盘缓存（0.3s，0 失败）**。
线上回归 13/14 正确秒段、2/2 负例拒答、28–111ms。
换指令模板或关闭指令后必须**索引与查询同时重建**，不能混用新旧向量。

本机标定集（16 条可回答 + 12 条不搭边问题）实测：

| 指标 | 优化前 | 优化后 |
|---|---|---|
| 完全跑题查询（返回 aliyun 截图 / 幻灯片 / 无关表格） | 7 条全部照常返回 | **7 条全部拒答** |
| 不搭边查询整体 | 0/12 拒答 | 10/12 拒答（漏过 2 条均命中了相关视频，只是秒段偏） |
| 可回答查询保留 | 16/16 | 13/16（3 条低分边界题被误拒，可调低 `VRAG_MIN_SCORE`） |
| 平均查询延迟 | 0.24–0.46s | 0.029–0.030s |

交叉编码门缓存热后的端到端实测（同一题集）：

| 指标 | 仅 cosine 门 | + 交叉编码门 |
|---|---|---|
| 可回答查询保留 | 13/16 | **14/16** |
| 正确秒段 top1 | 12/12 | 12/12 |
| 不搭边查询拒答 | 10/12 | 10/12 |
| 可回答查询平均返回条数 | 5（强制 top_k） | **1.7**（只留判定相关的） |
| 不搭边查询平均返回条数 | 0.2 | 0.2 |
| 平均延迟 | 0.038s | 0.033–0.053s |

例如「得奖的是喜人奇妙夜第二季」现在只返回 1 条（cosine 0.5078 / CE 0.797，79.12–84.08s），不再附带 4 条凑数结果。首次遇到新 query 时走降级路径（cosine 门，0.038s），后台约 15 秒补热后自动切换；`./run_demo.sh ce-status` 可看缓存与计算量。

**交叉编码门离线标定**（16 可回答 + 12 不搭边，逐 pair CPU 打分）：

| 门 | 保留可回答 | 拒答不搭边 | 正确秒段 top1 |
|---|---|---|---|
| cosine 0.49（第 3 层） | 13/16 | 10/12 | 14/14 |
| CE 0.48 用作**重排** | — | — | **11/14**（退化） |
| CE 0.48 用作**门 + 过滤** | **14/16** | 10/12 | 14/14（排序不变） |

7 条"完全跑题"（天气 / 红烧肉 / 快递 / 辞职信 / 矿泉水品牌 / 水印 / 自然风光）CE 分数 0.273–0.377，全部低于 0.48；必过题多在 0.51–0.85。漏过的 2 条不搭边题（0.590、0.633）实际命中了相关视频、只是秒段偏，属于灰色地带。

**已知边界**：本语料仅 58 个片段、dense 为全量暴力检索，混合路对 top1 没有额外提升；把候选池从 10 扩到 20/30/58 在纯 cosine 重排下反而从 14/14 掉到 13/14——**瓶颈不是召回数量，是排序信号**。交叉编码解决了"是否相关"，但 CPU 上约 3 秒/候选，只能靠缓存 + 快路径降级兼顾延迟。细粒度 OCR、yes-no 音轨事件、时序指代类问题仍需"检索 + VLM 读画面回答"，不是 embedding 检索或交叉编码门能独立解决的。

回滚到旧链路：

```bash
VRAG_EMBED_MODEL=Qwen3-VL-Embedding-2B \
VRAG_CORPUS_PATHS=search_engine/corpus/all_index,search_engine/corpus/image_index,search_engine/corpus/video_index \
python search_engine/search_engine_api.py
```

---

## ✅ 本地可运行方案（2026-12 更新）

> 这一节是经过本机实测的最短路径：Python 3.13 + CUDA 13 + torch 2.11 + transformers 5.27 + Qwen3-VL-Embedding-2B（8G 显存可跑）。

```bash
# 1) 依赖（用带 torch 的解释器；本机为 D:/Programs/Python313/python.exe）
pip install -r requirements.txt

# 2) 构建视频索引（图像索引已随仓库提供；视频索引首次需构建，约数分钟）
python search_engine/build_index.py video --bs 1 --max-frames 8

# 3) 启动检索服务 + 本地 UI（不需要 API Key）
./run_demo.sh retrieval
# 打开 http://localhost:8501，试试 “Qwen3 Max 大模型”

# 只启动 API：
python search_engine/search_engine_api.py
curl -X POST http://localhost:8001/search \
  -H "Content-Type: application/json" \
  -d '{"queries": ["Qwen3 Max 大模型"], "top_k": 3}'
```

**视频检索问题已修复：**

| 问题 | 修复 |
|------|------|
| `qwen-vl-utils` 把 `file://D:/...` 直接传给 torchcodec，解码失败后回退到 torchvision，而 torchvision ≥0.26 已移除 `read_video` | 统一传绝对路径（无 `file://`），并强制 `FORCE_QWENVL_VIDEO_READER=torchcodec` |
| embedding 脚本把视频解码异常静默降级为 `"NULL"` 文本向量，所有坏视频变成同一个向量 | 改为明确抛错；索引构建按批次隔离，坏文件不会污染索引 |
| 索引里的路径是相对路径（Windows 反斜杠），换工作目录就找不到文件 | 加载/检索时统一解析为绝对路径 |
| API 只加载图像索引，且 `vrag_ret` 只返回图片 | 默认同时加载图像+视频索引，返回视频路径 |
| 没有统一构建入口，两份重复的 350 行脚本 | 新增 `search_engine/build_index.py`，旧脚本保留兼容入口 |

**可选升级：两阶段检索**

当前默认使用 WeMM `/score` 原生多模态精排（见上文）。旧版 Qwen3-VL-Reranker-2B 权重已从 ModelScope 下载到 `D:/VRAG/Qwen3-VL-Reranker-2B`，需要时显式切换：

```bash
VRAG_RERANK_BACKEND=qwen3vl VRAG_RERANKER_DEVICE=cpu VRAG_RERANKER_CANDIDATES=3 \
python search_engine/search_engine_api.py
```

Embedding 负责大范围召回，Reranker 用交叉注意力对候选精排。`VRAG_RERANK_BACKEND=none` 时为纯向量检索。

---

## 🧩 片段级全模态资料库（文本 / 表格 / 图像 / 音频 / 视频）

系统现在按“片段”而不是“整份文件”建立索引，并用自然语言检索。每个命中片段都带原始资料名称、位置（字符区间 / 行列 / 时间段）、可点击超链接；音频和视频可直接在页面播放并跳到命中时刻。

```bash
# 1) 把六类资料放进一个目录（样例已放在 search_engine/corpus/all）
#    .txt/.md/.json、.csv/.tsv/.xlsx、.jpg/.png、.mp3/.wav、.mp4/.mov

# 2) 一步完成：切分 + ASR 转写 + embedding + FAISS 索引
#    语音识别默认用 ModelScope 的 iic/SenseVoiceSmall（FunASR + VAD，中文更准、带精确时间戳）；
#    FunASR 不可用时会回退到 ModelScope 的 faster-whisper-small，再回退 DashScope ASR。
#    默认中文识别；其他语言可设 VRAG_ASR_LANG=en/yue/ja/ko。
python search_engine/build_all_index.py \
  --input search_engine/corpus/all \
  --output search_engine/corpus/all_index \
  --asr-model small --window 10

# 4) 重启 API（会同时加载 all_index 和旧索引），再打开 UI
python search_engine/search_engine_api.py
# 另一个终端：streamlit run demo/retrieval_app.py
```

**片段策略：**

| 模态 | 切分方式 | 位置信息 | 播放/打开 |
|------|----------|----------|-----------|
| 文本 | 约 800 字符、100 字符重叠 | 字符起止 | 超链接打开原文 |
| 表格 | 每 12 行一组，表头自动带入 | 行号范围 | 超链接打开表格 |
| 图像 | 单图一片段 | 页码 1 | 超链接打开图片 |
| 音频 | faster-whisper 带时间戳转写，按 10 秒窗口切片 | 起止秒数 | `<audio>` 播放器 + `#t=` 跳转 |
| 视频 | 按 10 秒抽片段，ffmpeg 切片 + Qwen3-VL 编码，叠加旁白文字 | 起止秒数 | `<video>` 播放器 + `#t=` 跳转 |

API 的 `/media/<相对路径>` 静态挂载负责提供原始语料，因此超链接与播放器都能直接访问原文件。音频检索当前基于语音转写文本（语义检索）；如需环境声/音乐的声音语义检索，可再接入 CLAP 类音频 embedding。

---

## 🔍 Build Your Own Retriever

### Step 1: Prepare Corpus

**Images**: Place image files directly in the corpus directory:
```bash
cp /path/to/your/images/*.jpg search_engine/corpus/image/
```

**PDFs**: Convert PDF documents to images:
```bash
mkdir -p search_engine/corpus/pdf
cp /path/to/your/documents/*.pdf search_engine/corpus/pdf/
python search_engine/corpus/pdf2images.py
```

**Videos**: Split long videos into smaller chunks:
```bash
./search_engine/corpus/splitVideo.sh -i /path/to/videos -o search_engine/corpus/video -d 60
```

### Step 2: Build Index

**Supported Embedding Models:**

| Model | Dimension | Notes |
|-------|-----------|-------|
| `Alibaba-NLP/GVE-3B` | 2048 | Qwen2.5-VL-based embedding |
| `Alibaba-NLP/GVE-7B` | 3584 | Higher quality, more VRAM |
| `Qwen/Qwen3-VL-Embedding-2B` | 2048 | Qwen3-VL-based embedding |
| `Qwen/Qwen3-VL-Embedding-8B` | 4096 | Higher quality, more VRAM |

**Build the Index:**
```python
from search_engine.search_engine import SearchEngine

# Initialize with your chosen embedding model
engine = SearchEngine("/path/to/Qwen3-VL-Embedding-2B")

# Build index from your corpus
engine.build_index(
    input_dir="search_engine/corpus/image",
    index_output_path="search_engine/corpus/image_index",
    corpus_output_path="search_engine/corpus/image_index",
    bs=16  # Adjust based on memory
)
```

> **Note:** The index is automatically saved periodically. If interrupted, re-running will resume from the last checkpoint.

### Step 3: Start Search Engine API

Edit `search_engine/search_engine_api.py` to configure paths:
```python
model_path = "/path/to/your/embedding/model"
corpus_path = ["search_engine/corpus/image_index"]
```

Launch the API server:
```bash
python search_engine/search_engine_api.py
```

Test the endpoint:
```bash
curl -X POST http://localhost:8001/search \
    -H "Content-Type: application/json" \
    -d '{"queries": ["your search query"], "top_k": 3}'
```

---

## 💻 Run Demo

### VimRAG Demo (Recommended)

VimRAG uses Qwen3.5-Plus via DashScope API — no local GPU required for model inference.

<div align="center">
<img src="assets/vimrag.png" width="80%" />
</div>

**Features:**
- Real-time DAG visualization of reasoning process
- Multimodal memory graph
- Extended thinking mode
- Streaming output

**Launch:**
```bash
export DASHSCOPE_API_KEY=your_api_key
./run_demo.sh vimrag
```

**Manual Launch:**
```bash
# Terminal 1: Start search engine
python search_engine/search_engine_api.py

# Terminal 2: Launch Streamlit demo
streamlit run demo/vimrag_app.py
```

**Configuration Options:**

| Option | Default | Description |
|--------|---------|-------------|
| API Base URL | `https://dashscope.aliyuncs.com/compatible-mode/v1` | DashScope Qwen API endpoint |
| Search Engine URL | `http://localhost:8001/search` | Local search engine endpoint |
| Model | `qwen3.5-plus` | Model to use (supports multimodal reasoning) |
| Max Steps | `20` | Maximum reasoning iterations |
| Search Top-K | `3` | Number of results per search |

**Programmatic Usage:**
```python
import os
from demo.vimrag_agent import VimRAG

agent = VimRAG(
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    search_url="http://localhost:8001/search",
    model_name="qwen3.5-plus",
    api_key=os.environ.get("DASHSCOPE_API_KEY"),
    enable_thinking=True
)

for event in agent.run({"query": "Your question here"}):
    if event["event"] == "answer":
        print(event["content"])
```

### VRAG Demo (Local Model)

<div align="center" style="background-color: #f0f0f0; padding: 5px; border-radius: 5px;">
  <table style="border-collapse: collapse; margin: 0 auto;">
    <tr>
      <td style="padding: 5px;">
        <img src="assets/gif1.gif" alt="GIF1" width="200" style="border-radius: 5px;" loop="infinite">
      </td>
      <td style="padding: 5px;">
        <img src="assets/gif2.GIF" alt="GIF2" width="200" style="border-radius: 5px;" loop="infinite">
      </td>
      <td style="padding: 5px;">
        <img src="assets/gif3.GIF" alt="GIF3" width="200" style="border-radius: 5px;" loop="infinite">
      </td>
    </tr>
  </table>
</div>

<https://github.com/user-attachments/assets/6d9bd7af-4ad9-4804-910b-2b2c5b2e0c35>

<https://github.com/user-attachments/assets/22c90e3e-ec04-4967-9bb9-52d8c1ebd410>


VRAG uses a locally deployed Qwen2.5-VL-7B model via vLLM.

**Launch:**
```bash

./run_demo.sh vrag
```

**Manual Launch:**
```bash
# Terminal 1: Start search engine (port 8001)
python search_engine/search_engine_api.py

# Terminal 2: Start vLLM server (port 8002)
vllm serve autumncc/Qwen2.5-VL-7B-VRAG \
    --port 8002 \
    --host 0.0.0.0 \
    --limit-mm-per-prompt image=10 \
    --served-model-name Qwen/Qwen2.5-VL-7B-Instruct

# Terminal 3: Launch Streamlit demo
streamlit run demo/app.py
```

**Programmatic Usage:**
```python
from demo.vrag_agent import VRAG

vrag = VRAG(
    base_url="http://0.0.0.0:8002/v1",
    search_url="http://0.0.0.0:8001/search",
    generator=False,
    api_key="EMPTY"
)

answer = vrag.run("Your question here")
```

---

## ⚙️ Model Training

### VRAG-RL

Training code for VRAG-RL is available in the `VRAG-RL/` directory.

**Installation:**
```bash
cd VRAG-RL
pip install -e .
pip install -r requirements_train.txt
```

**Start Training:**
```bash
./train_grpo_qwen2_5_vl_7b.sh
```

<div align="center">
<img src="assets/rl.jpg" width="80%" />
</div>

See [`VRAG-RL/README.md`](VRAG-RL/README.md) for detailed training instructions.

### VimRAG

> **Note:** VimRAG training code (Qwen3-VL) will be released after company review.

<div align="center">
<img src="assets/vimrag_train.png" width="90%" />
</div>


---

## 📁 Project Structure

```
VRAG/
├── demo/                      # Demo applications
│   ├── app.py                 # VRAG Streamlit demo
│   ├── retrieval_app.py       # Local multimodal retrieval UI (no API key)
│   ├── vimrag_app.py          # VimRAG Streamlit demo
│   ├── vrag_agent.py          # VRAG agent implementation
│   └── vimrag_agent.py        # VimRAG agent implementation
├── search_engine/             # Multimodal retrieval engine
│   ├── models/                # Embedding + optional reranker implementations
│   ├── corpus/                # Corpus and index storage
│   ├── build_index.py         # Unified index builder (image / video / text)
│   ├── search_engine.py       # Core search engine
│   └── search_engine_api.py   # FastAPI server
├── VRAG-RL/                   # RL training framework
│   ├── verl/                  # Training infrastructure
│   ├── vrag_agent/            # Agent for training
│   └── train_grpo_qwen2_5_vl_7b.sh
├── assets/                    # Images and demos
├── requirements.txt           # Dependencies
└── run_demo.sh                # Launch script
```

---

## 🙏 Acknowledgments

This work is implemented based on [ViDoRAG](https://github.com/Alibaba-NLP/ViDoRAG), [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory), [Search-R1](https://github.com/PeterGriffinJin/Search-R1), and [verl](https://github.com/volcengine/verl). We greatly appreciate their valuable contributions to the community.

---

## 📝 Citation

```bibtex
@article{wang2025vrag,
  title={Vrag-rl: Empower vision-perception-based rag for visually rich information understanding via iterative reasoning with reinforcement learning},
  author={Wang, Qiuchen and Ding, Ruixue and Zeng, Yu and Chen, Zehui and Chen, Lin and Wang, Shihang and Xie, Pengjun and Huang, Fei and Zhao, Feng},
  journal={arXiv preprint arXiv:2505.22019},
  year={2025}
}

@article{wang2026vimrag,
  title={VimRAG: Navigating Massive Visual Context in Retrieval-Augmented Generation via Multimodal Memory Graph},
  author={Wang, Qiuchen and Wang, Shihang and Zeng, Yu and Zhang, Qiang and Zhang, Fanrui and Guo, Zhuoning and Zhang, Bosi and Huang, Wenxuan and Chen, Lin and Chen, Zehui and others},
  journal={arXiv preprint arXiv:2602.12735},
  year={2026}
}
```

---

## 🔗 Related Projects

Explore our additional research on Visual Retrieval-Augmented Generation:

[![ViDoRAG](https://img.shields.io/badge/GitHub-ViDoRAG-blue?logo=github)](https://github.com/Alibaba-NLP/ViDoRAG) [![GitHub stars](https://img.shields.io/github/stars/Alibaba-NLP/ViDoRAG?style=social)](https://github.com/Alibaba-NLP/ViDoRAG)

**ViDoRAG**: Visual Document Retrieval-Augmented Generation via Dynamic Iterative Reasoning Agents. A novel RAG framework that utilizes a multi-agent, actor-critic paradigm for iterative reasoning, enhancing the noise robustness of generation models.

---

<div align="center">
<sub>Made with ❤️ by Alibaba NLP</sub>
</div>
  
   
