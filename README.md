# GameRAG —— 游戏攻略知识库问答系统

面向游戏客服的版本化攻略 RAG 系统：游戏更新后新旧攻略并存，系统按 **游戏（game_id）+ 版本（version）** 检索攻略，
以「父块作上下文、子块做检索」的分层切分方式召回证据，通过逐句引用核验后才返回带来源标注的回答，证据不足则拒答。

## 技术栈

Python / FastAPI / LangChain / BGE-M3 / BM25 / BGE-Reranker / Milvus / Redis / MySQL

## 核心能力

1. **版本化分层切分与检索**
   - 攻略 Markdown 按二级标题切分为 800–1200 字的父块，再切分为 200–300 字的子块（约 40 字重叠，保留所属章节）。
   - Milvus 中通过标量过滤 `game_id == "..." && version == "..."` 限定游戏与版本（`version == "all"` 时不限版本）。
   - 检索在子块粒度匹配，命中后按 `parent_id` 回溯去重，取回对应父块作为生成上下文。
2. **混合检索与重排**
   - BGE-M3 稠密向量（HNSW + COSINE）召回 Top-20；BM25（jieba 分词 + 领域词典 + 停用词）召回 Top-20。
   - RRF 融合（`score = Σ 1/(k + rank)`，k=60），取前 15 个候选交给 BGE-Reranker-large 重排，按父块去重后取前 3 个父块送入大模型。
3. **逐句引用核验与拒答**
   - 大模型只基于上下文生成不带编号的答案，由程序逐句核验，避免模型引用编号错位。
   - 每句核对：BGE-M3 语义相似度 ≥ 0.45、关键术语覆盖率 ≥ 0.6、数字一致性（答案中的数字必须出现在原文）。
   - 通过句子占比 ≥ 0.8 才返回，并由程序在通过的句子后写入 `[n]` 引用编号；否则返回统一拒答语。
   - 重排分数过低（sigmoid < 0.15）或模型判断证据不足时同样拒答。
4. **FAQ 两级匹配**
   - 一级：Redis 精确查找（归一化问题 MD5 哈希 → FAQ 列表），命中即返回。
   - 二级：按游戏/版本分组的 BM25 模糊匹配，要求 softmax 置信度 ≥ 0.55 且查询-问题分词重合率 ≥ 0.5。
   - 约 25% 的查询直接由 FAQ 返回，不消耗大模型调用。
5. **评测体系**
   - 223 条人工标注评测集：FAQ 61 条（35 精确 + 26 改写）、RAG 142 条（含 gold_doc_ids / gold_evidence）、不可回答 20 条。
   - RAG 子集的问题由标注流程改写成玩家口语化提问（保留原问题于 `original_query`），更贴近客服真实 query 分布，也更能体现稠密检索与重排的价值。
   - 每条 RAG 样本的证据句自动定位到所在子块作为 gold child，在子块级 Top-5 上计算 NDCG@5 / Recall@5 / MRR@5 / 版本错误率。
   - 对比「版本过滤 + BM25」基线、混合检索+重排、以及去掉版本过滤的消融方案；另统计 FAQ 直达率、引用支持率、拒答率与不可回答集的拒答率。

## 目录结构

```
GameRAG/
├─ main.py                    # 入口：离线入库 / 交互问答
├─ rag_api.py                 # FastAPI 服务（HTTP + WebSocket）
├─ config.ini                 # 中间件地址、模型、检索与核验参数
├─ base/                      # Config / logger / 路径工具
├─ game_rag/
│  ├─ core/
│  │  ├─ models.py            # BGE-M3 与 BGE-Reranker 单例
│  │  ├─ chunking.py          # 父子分层切分（DP 保证字数区间）
│  │  ├─ vector_store.py      # Milvus 集合与向量检索
│  │  ├─ bm25_index.py        # 按 (game_id, version) 分组的 BM25 索引
│  │  ├─ retriever.py         # 混合检索：RRF 融合 → 重排 → 父块回溯
│  │  ├─ verifier.py          # 逐句引用核验与引用编号写入
│  │  ├─ rag_system.py        # 检索 → 生成 → 核验 → 拒答
│  │  └─ prompts.py           # 提示词与上下文格式化
│  ├─ faq/                    # MySQL / Redis 客户端与两级 FAQ 匹配
│  ├─ utils/text.py           # 归一化、分词、关键术语与数字抽取
│  ├─ qa_system.py            # 集成问答：FAQ 优先，未命中走 RAG + 会话历史
│  └─ data/
│     ├─ guides/{game}/{version}/*.md   # 15 篇攻略（原神 4.8/5.0、星铁 1.6/2.0、黑神话 1.0）
│     ├─ faq/game_faq.csv               # 69 条常见问题
│     └─ eval/eval_set.jsonl            # 223 条评测集
├─ eval/run_eval.py           # 离线评测脚本（支持断点续跑）
├─ scripts/build_eval.py      # 评测集构建脚本
├─ scripts/paraphrase_eval.py # RAG 评测问题口语化改写（调用 qwen-plus）
├─ static/index.html          # 前端页面（深色工作台：游戏/版本切换、流式回答、引用定位、核验明细、会话历史）
└─ models/                    # 本地模型：bge-m3、bge-reranker-large
```

## 快速开始

### 1. 中间件

Milvus / Redis / MySQL 由 docker 启动（示例环境：`192.168.88.101`，见 `config.ini`）。
默认配置：Milvus `192.168.88.101:19530`（database `gamerag`，collection `gamerag_doc`）、
Redis `192.168.88.101:6379` db=1、MySQL `192.168.88.101:3306` database `gamerag`。

### 2. 安装依赖与模型

```bash
pip install -r requirements.txt
# 将 BGE-M3 与 bge-reranker-large 放到 models/ 下：
#   models/bge-m3/
#   models/bge-reranker-large/
```

大模型调用使用阿里云百炼兼容 OpenAI 接口（默认 `qwen-plus`），需设置环境变量 `BAILIAN_APIKEY`（或 `AliApiKey`），
也可在 `config.ini` 的 `[model] dashscope_api_key` 直接填写。

设备默认 `auto`（有 CUDA 用 GPU，否则 CPU），可通过环境变量 `GAMERAG_DEVICE=cuda|cpu` 覆盖。

### 3. 离线入库

```bash
python main.py --data --rebuild   # 导入 FAQ（MySQL + Redis）→ 切分攻略 → 写入 Milvus
python main.py --data             # 增量 upsert
python main.py --faq              # 仅初始化 FAQ
```

输出示例：`FAQ 69 条, 文档 15 篇, 父块 30 个, 子块 107 个, 越界父块 0, 越界子块 0`。

### 4. 启动服务

```bash
uvicorn rag_api:app --host 0.0.0.0 --port 8000
# 浏览器打开 http://127.0.0.1:8000/
```

接口：

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/games` | 游戏与版本列表 |
| POST | `/api/query` | 非流式问答：`{query, game_id, version, session_id}` |
| WS | `/api/stream` | WebSocket 流式问答：先返回完整核验后的答案，再分片推送 |
| GET | `/api/stats` | 运行统计（FAQ 命中率、拒答率、子块数） |
| GET | `/api/history/{session_id}` | 会话历史（保留最近 5 轮） |
| DELETE | `/api/history/{session_id}` | 清除会话历史 |
| GET | `/health` | 健康检查 |
| GET | `/` | 前端页面 |

### 5. 离线评测

```bash
python eval/run_eval.py --stage faq        # FAQ 两级匹配
python eval/run_eval.py --stage retrieval  # 检索排序对比（基线 / 本文 / 消融）
python eval/run_eval.py --stage answer     # 端到端生成、引用核验与拒答
python eval/run_eval.py                    # 全流程并生成 eval/report.md / report.json
```

评测结果逐条写入 `eval/results_*.jsonl`，中断后默认续跑；加 `--no-resume` 重跑。

## 评测结果

完整报告见 [eval/report.md](eval/report.md)（设备：CPU；评测集 223 条：FAQ 61 / RAG 142 / 不可回答 20）。

| 项目 | 结果 |
| --- | --- |
| FAQ 全量查询直接命中率 | 27.8%（62/223；Redis 精确 35 + BM25 模糊 27） |
| FAQ 子集命中率 | 88.5%（54/61）；非 FAQ 查询误命中率 4.9% |
| 检索 NDCG@5（基线：版本过滤 + BM25） | 0.7987 |
| 检索 NDCG@5（混合检索 + 重排） | **0.9091（+11.04 个百分点）** |
| 检索 NDCG@5（消融：BM25 不过滤版本） | 0.7222，版本错误率 30.4% |
| RAG 可回答集返回答案数 | 135/142（95.1%），其余 7 条拒答（6 条引用核验未通过、1 条模型判断证据不足） |
| 已返回答案的引用支持率 | 100.0%（逐句核验后写入 `[n]`，不通过即拒答） |
| 已返回答案的来源版本错误率 | 0.0% |
| 不可回答集拒答率 | 90.0%（18/20） |
| 单次 RAG 回答耗时（CPU） | 平均 15.6 s，P95 18.7 s（GPU 可显著降低） |

> 说明：评测集中的 RAG 问题由 `scripts/paraphrase_eval.py` 改写成玩家口语化提问（原问题保存在 `original_query`），
> 评测时由 `gold_evidence` 自动定位所在子块作为 gold child，在子块级 Top-5 上计算 NDCG@5。
> 当前知识库为 15 篇攻略、107 个子块的小规模演示语料，检索指标已接近饱和；语料规模扩大后混合检索与重排的优势会更明显。

## 关键配置（config.ini）

| 配置段 | 参数 | 默认值 | 说明 |
| --- | --- | --- | --- |
| retrieval | `parent_chunk_min/max` | 800 / 1200 | 父块字数区间 |
| retrieval | `child_chunk_min/max` | 200 / 300 | 子块字数区间 |
| retrieval | `dense_top_k` / `bm25_top_k` | 20 / 20 | 两路召回数 |
| retrieval | `rrf_k` | 60 | RRF 平滑常数 |
| retrieval | `rerank_pool` | 15 | 进入重排的候选数 |
| retrieval | `candidate_m` | 3 | 送入大模型的父块数 |
| verification | `semantic_threshold` | 0.45 | 句子-原文语义相似度下限 |
| verification | `key_info_threshold` | 0.6 | 关键术语覆盖率下限 |
| verification | `min_supported_ratio` | 0.8 | 通过核验句子占比下限 |
| verification | `min_rerank_score` | 0.15 | 最高重排分数下限，低于则拒答 |
| faq | `bm25_threshold` / `min_token_overlap` | 0.55 / 0.5 | FAQ 模糊匹配门槛 |
