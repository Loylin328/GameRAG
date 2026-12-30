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
6. **增量更新与数据源监控**
   - 文档、子块两级内容哈希（`ingest_state.json`）对比上次入库状态：未变化文档不加载模型、不重算向量；变化的文档只重算受影响子块，并删除已失效的旧子块。
   - `scripts/watch_sources.py` 抓取 `sources.json` 中配置的公告源，按页面哈希缓存去重，发现新版本后输出待更新文档与章节清单及操作步骤。
   - 每次同步生成 `manifest.json`（文档/版本/子块数/状态）与 `logs/ingest_report.json`（变更与耗时报告），便于版本迭代留痕。

## 目录结构

```
GameRAG/
├─ main.py                    # 入口：离线入库 / 交互问答
├─ rag_api.py                 # FastAPI 服务（HTTP + WebSocket）
├─ config.example.ini         # 配置模板（复制为 config.ini 后修改；config.ini 不提交）
├─ base/                      # Config / logger / 路径工具
├─ game_rag/
│  ├─ core/
│  │  ├─ models.py            # BGE-M3 与 BGE-Reranker 单例
│  │  ├─ chunking.py          # 父子分层切分（DP 保证字数区间）
│  │  ├─ incremental.py       # 增量同步：文档/子块哈希、变更计划、状态与 manifest
│  │  ├─ vector_store.py      # Milvus 集合、向量检索与按 id 清理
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
│     ├─ eval/eval_set.jsonl            # 223 条评测集
│     ├─ sources.json                   # 版本监控源配置（公告页 + 版本号正则）
│     ├─ manifest.json                  # 当前知识库清单（文档/版本/子块数/状态）
│     └─ ingest_state.json              # 增量同步状态（文档与子块哈希）
├─ eval/run_eval.py           # 离线评测脚本（支持断点续跑）
├─ scripts/build_eval.py      # 评测集构建脚本
├─ scripts/paraphrase_eval.py # RAG 评测问题口语化改写（调用 qwen-plus）
├─ scripts/watch_sources.py   # 公告源监控：发现新版本/新公告并生成更新清单
├─ scripts/auto_update_guides.py # 根据官方更新说明自动新增/修改攻略正文（LLM + 切分校验）
├─ static/index.html          # 前端页面（深色工作台：游戏/版本切换、流式回答、引用定位、核验明细、会话历史）
└─ models/                    # 本地模型：bge-m3、bge-reranker-large
```

## 快速开始

### 1. 中间件

Milvus / Redis / MySQL 由 docker 启动（示例环境：`192.168.88.101:19530 / 6379 / 3306`）。
先复制模板生成本地配置，再按实际环境修改（`config.ini` 已加入 `.gitignore`，不会提交到仓库）：

```bash
cp config.example.ini config.ini
```

模板默认：Milvus `127.0.0.1:19530`（database `gamerag`，collection `gamerag_doc`）、
Redis `127.0.0.1:6379` db=1、MySQL `127.0.0.1:3306` database `gamerag`。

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
python main.py --data --rebuild   # 清空集合全量重建（首次部署 / 怀疑状态不一致时用）
python main.py --data             # 增量同步：对比内容哈希，只重算变化的文档与子块
python main.py --data --dry-run   # 只打印变更清单，不写 FAQ / Milvus / 状态文件
python main.py --faq              # 仅初始化 FAQ
```

输出示例：`增量同步完成：无文档变更，跳过全部子块重算；知识库共 107 个子块（0.4s）。`
或修改文档后：`~ genshin/5.0/build_guide.md | 更新子块 3，删除 0 | 影响章节: 一、……、二、……`。

### 3.1 版本迭代时的增量更新流程

```bash
# 1) 检查公告源是否出现新版本（页面未变化会跳过解析；可定时任务每 2-4 周执行）
python scripts/watch_sources.py
python scripts/watch_sources.py --url "<公告页URL>" --game genshin --force   # 临时检测单个来源

# 2) 自动生成新版本攻略正文：拉取官方「版本更新说明」，以当前最新版为底稿让大模型
#    新增相关章节、修改冲突内容、保留未变化章节，并校验切分字数区间（父块/子块）
python scripts/auto_update_guides.py --game genshin --version 7.3 --output-dir logs/_preview  # 先预览
python scripts/auto_update_guides.py --game genshin --version 7.3 --ingest                  # 写入 guides 并增量入库
#    仅更新部分文档：--docs build_guide.md,combat_guide.md；原地修订当前版本：--in-place（自动备份到 logs/backup_*）

# 3) 如未加 --ingest，手动预览并执行增量入库（未变化文档不加载模型、不重算向量）
python main.py --data --dry-run
python main.py --data

# 4) 新版本检索/引用回归
python eval/run_eval.py --stage retrieval
```

相关产物：`game_rag/data/ingest_state.json`（文档与子块哈希状态）、`game_rag/data/manifest.json`（知识库清单）、
`logs/ingest_report.json`（每次同步的变更与耗时报告）、`game_rag/data/.state/watch_state.json`（已见公告 id/页面哈希缓存）。

`sources.json` 支持两种来源：
- `type: "api"`：适配返回 JSON 的官网新闻接口（`items_path` 指定列表路径，`id_field/title_field/date_field` 指定字段），会从标题抽取版本号，并按公告 id 对比发现“新增公告”；原神默认已配置官网新闻列表接口（`iChanId=719` 最新资讯，可调 `iPageSize` 看更多条）。
- `type: "html"`：直接抓静态 HTML 并用 `version_regex` 匹配版本号，适合服务端渲染页面；纯 JS 动态渲染页（如未配接口的官网首页）原始 HTML 中只有旧 meta 信息，会提示“页面有变化但未识别到版本号”。

`watch_sources.py` 负责“变更发现 + 清单”；`auto_update_guides.py` 负责“自动改写正文”：它会自动找到目标版本的官方更新说明，逐篇生成新版本 Markdown（输出新增/修改/保留/删除章节清单到 `logs/auto_update_report.json`），并强制校验父块 800-1200 / 子块 200-300 字约束（不通过自动重试）。生成内容基于官方更新说明与上一版攻略，属于自动草稿，正式发布前建议人工抽检；不会自动修改 FAQ 与评测集。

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

完整报告见 [eval/report.md](eval/report.md)，各指标定义、计算方式与面试讲解见 [eval/metrics_guide.md](eval/metrics_guide.md)（设备：CPU；评测集 223 条：FAQ 61 / RAG 142 / 不可回答 20）。

| 项目 | 结果 |
| --- | --- |
| FAQ 全量查询直接命中率 | 27.8%（62/223；Redis 精确 35 + BM25 模糊 27） |
| FAQ 子集命中率 | 88.5%（54/61）；非 FAQ 查询误命中率 4.9% |
| 检索 NDCG@5（基线：版本过滤 + BM25） | 0.7987（MRR@5 0.7545，Recall@5 0.9437） |
| 检索 NDCG@5（混合检索 + 重排） | **0.9091（+11.04 个百分点，MRR@5 0.8917，Recall@5 0.9718）** |
| 检索 NDCG@5（消融：BM25 不过滤版本） | 0.7222，版本错误率 30.4% |
| 有版本过滤的版本错误率（基线 / 本文） | 0.0% / 0.0% |
| RAG 可回答集返回答案数 | 135/142（95.1%），其余 7 条拒答（6 条引用核验未通过、1 条模型判断证据不足） |
| 可回答集误拒率 | 4.9%（7/142） |
| 已返回答案的引用支持率 | 100.0%（逐句核验后写入 `[n]`，不通过即拒答） |
| 已返回答案的来源版本错误率 | 0.0% |
| 不可回答集拒答率 | 90.0%（18/20） |
| 判定与人工标注一致率（可回答/不可回答） | 94.4%（153/162） |
| 回答与人工标注证据句一致率 | 83.0% |
| 引用来源命中人工标注文档比例 | 94.8%（128/135） |
| 单次 RAG 回答耗时（CPU） | 平均 15.6 s，P95 18.7 s（GPU 可显著降低） |

> 说明：评测集中的 RAG 问题由 `scripts/paraphrase_eval.py` 改写成玩家口语化提问（原问题保存在 `original_query`），
> 评测时由 `gold_evidence` 自动定位所在子块作为 gold child，在子块级 Top-5 上计算 NDCG@5。
> 评测基于 223 条固定评测集（FAQ 61 / RAG 142 / 不可回答 20）在 15 篇基础攻略、107 个子块上完成；后续新增的 7.3 攻略（3 篇、32 个子块）不参与该评测集，指标不受影响。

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
