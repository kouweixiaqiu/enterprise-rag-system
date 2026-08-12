# 企业知识库 RAG 智能问答系统

这是一个可复现的企业文档 RAG（Retrieval-Augmented Generation）项目，覆盖文档上传与异步处理、检索分块、Dense/BM25/Hybrid 检索、Cross-Encoder 重排、带引用的答案生成、离线评测，以及 FastAPI 服务和简洁的浏览器界面。

仓库将两类数据严格隔离：

- **TechQA 实验层**：用于复现固定数据集上的索引、检索、重排和生成评测；配置位于 `configs/`，生成的数据、模型与索引默认不提交 Git。
- **运行时服务层**：从空知识库开始，上传文件和 SQLite 数据库存放在 `data/runtime/`，索引快照存放在 `artifacts/runtime/`；运行时上传不会修改 TechQA 实验产物。

## 核心功能

- 支持 UTF-8 文本、Markdown、可提取文本的 PDF 和 DOCX。
- 以后台任务完成解析、分块、向量化和索引构建，并可查询文档与任务状态。
- 提供 Dense、BM25、Hybrid、Reranker 四种检索方法。
- 通过 OpenRouter 调用 `deepseek/deepseek-chat-v3.1`，返回结构化答案、原文区间和可解析引用。
- 使用 SQLite、FAISS、BM25S 和带校验清单的版本化索引快照；构建失败时保留上一份可用快照。
- 提供存活、就绪和系统状态接口，以及数据库迁移与容器化运行方案。

## 技术栈

- Python 3.12、FastAPI、Uvicorn、Pydantic
- SQLAlchemy、Alembic、SQLite
- `BAAI/bge-base-en-v1.5`、Sentence Transformers、FAISS
- BM25S、Reciprocal Rank Fusion（RRF）
- `BAAI/bge-reranker-base` Cross-Encoder
- OpenAI Python SDK（OpenRouter 兼容接口）
- Docker Compose、pytest

## 处理流程

```text
TXT / Markdown / PDF / DOCX
        │
        ▼
不可变原始文件 → 解析 → paragraph-v1 分块 → SQLite 文档/任务状态
                                             │
                       ┌─────────────────────┴─────────────────────┐
                       ▼                                           ▼
           BGE 向量 + FAISS IndexFlatIP                    BM25S 倒排索引
                       └─────────────────────┬─────────────────────┘
                                             ▼
                    Dense / BM25 / RRF Hybrid / Cross-Encoder
                                             │
                                             ▼
                       Dense top-5 文档上下文 → LLM 生成
                                             │
                                             ▼
                              答案 + 文件/分块/字符区间引用
```

上传后的状态流转如下：

```text
uploaded → parsing → chunking → embedding → indexing → ready
                                                    ↘ failed
```

删除也是异步任务：`ready → deleting → indexing → deleted`。只有包含目标文档且通过校验的快照成为 active 后，文档才会进入 `ready`；删除最后一份文档时会激活显式空快照。

## 四种检索方案

| 方法 | 实现 | 特点与当前定位 |
|---|---|---|
| Dense | `BAAI/bge-base-en-v1.5` + 归一化向量 + FAISS `IndexFlatIP` | 语义召回强；固定生成链路使用其 top-5 文档。运行时默认使用 CPU。 |
| BM25 | BM25S Robertson，`k1=1.5`、`b=0.75` | 对产品名、错误码和精确术语敏感，不依赖 GPU。 |
| Hybrid | Dense 与 BM25 排名经 RRF 融合，`rrf_k=60`、等权 | 当前最终检索方案；兼顾语义与关键词，在去污染 DEV 上取得最高 R@1 和 MRR。 |
| Reranker | Hybrid top-20 候选经 `BAAI/bge-reranker-base` Cross-Encoder 重排 | 作为实验与可选接口保留；固定配置要求 CUDA/float32，本次评测低于 Hybrid。 |

检索最终选择 **Hybrid**。在检索评测的去污染 DEV 147 个问题上，124 个问题的正确文档排在第 1 位，因此 R@1 为 `124/147 = 0.8435`；正确文档倒数排名的均值 MRR 为 `0.8964`。这两项均为四种方案最高。相比只使用 Dense 或 BM25，Hybrid 更适合同时处理自然语言语义和企业文档中的精确术语。Reranker 不仅引入 CUDA 依赖，本次固定评测的各项指标也低于 Hybrid，因此不作为默认选择。

需要区分的是，`/api/v1/query` 的**生成上下文选择**仍固定使用 Dense：配置记录的 TRAIN Recall@5 为 Dense `0.9267`、Hybrid `0.9178`、Reranker `0.9200`，所以五文档生成上下文选择了 Dense。这是生成链路的固定实验决策，不改变 Hybrid 作为最终通用检索方案的结论。

## TechQA 数据集与真实评测结果

项目使用固定版本的 [NVIDIA TechQA-RAG-Eval](https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval)，数据源 revision 为 `0b5bbc84b7f07d6d09d063130e90b716d8d4a32a`。处理后包含：

- 496 篇唯一文档、2,701 个分块；
- 450 个 TRAIN 可回答问题、160 个 DEV 可回答问题；
- 去除与 TRAIN 问题文本完全重复的 DEV 样本后，得到 147 个去污染 DEV 问题；
- 生成评测排除 2 个空答案样本，因此 full DEV generation 使用 158 个问题。

检索评测以 `document_id` 为单位：R@K 表示正确文档出现在前 K 个唯一文档中的比例，MRR 使用正确文档首个命中名次的倒数。以下数字来自本地固定评测产物，并汇总在 Git 跟踪的轻量公开证据 [public_evaluation_snapshot.json](docs/public_evaluation_snapshot.json) 中；原始数据、逐题结果、完整生成回答、模型和索引仍不提交 Git。这里没有重新运行全量模型评测。

| 去污染 DEV（147 题） | R@1 | R@3 | R@5 | MRR |
|---|---:|---:|---:|---:|
| Dense | 0.8095 | **0.9456** | **0.9660** | 0.8813 |
| BM25 | 0.8367 | 0.8844 | 0.9388 | 0.8730 |
| **Hybrid** | **0.8435** | 0.9388 | 0.9456 | **0.8964** |
| Reranker | 0.7211 | 0.8299 | 0.9116 | 0.7995 |

固定带引用生成评测的 full DEV generation（158 题）结果为：citation precision `0.8175`、citation presence rate `0.9815`、gold-document citation rate `0.8544`、token F1 `0.3161`、ROUGE-L F1 `0.2464`。其中 citation presence rate 的分母是未标记 `insufficient_context` 的 108 条回答，106 条至少包含一个有效引用，即 `106/108 = 0.9815`；它只衡量引用是否出现，不是回答准确率。citation precision 是逐题计算“有效引用中指向 gold document 的比例”后再取均值，也不是事实正确率。token F1 和 ROUGE-L 是确定性的文本重叠指标，同样不等同于准确率；生成结果还受外部模型服务影响。

## 项目结构

```text
enterprise-rag-system/
├── configs/                 # 数据、检索、重排、生成和服务固定配置
├── scripts/                 # TechQA 下载/处理及各基线构建入口
├── src/enterprise_rag/
│   ├── api/                 # FastAPI 路由、请求与响应模型
│   ├── data/                # TechQA 下载与标准化
│   ├── retrieval/           # 分块与检索数据构建
│   ├── dense/               # BGE 编码、FAISS 索引与评测
│   ├── sparse/              # BM25、RRF Hybrid 与评测
│   ├── rerank/              # Cross-Encoder 重排与评测
│   ├── generation/          # Prompt、OpenRouter 客户端与生成评测
│   ├── ingestion/           # 上传、解析、后台任务和文件存储
│   ├── runtime/             # 运行时索引快照与恢复
│   ├── service/             # 检索与问答编排
│   ├── db/                  # SQLAlchemy 模型和数据库会话
│   ├── templates/           # 浏览器页面
│   └── static/              # 页面脚本与样式
├── alembic/                 # 数据库迁移
├── tests/                   # 离线自动化测试
├── Dockerfile
└── compose.yaml
```

## 本地运行

要求 Python `>=3.12,<3.13`。

```bash
python3.12 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -e ".[dev]"
mkdir -p data/runtime
./.venv/bin/python -m alembic upgrade head
./.venv/bin/uvicorn enterprise_rag.api.main:app \
  --host 0.0.0.0 --port 8000 --workers 1
```

访问 <http://localhost:8000/> 使用演示页面，访问 <http://localhost:8000/docs> 查看 OpenAPI/Swagger。应用启动不会自动执行 Alembic；迁移必须显式运行。当前后台队列与索引构建器要求单进程，因此只支持一个 Uvicorn worker。

## Docker 运行

Docker 使用 CPU 版 PyTorch 构建运行时 Dense 检索镜像。先显式执行迁移，再启动应用：

```bash
cp .env.example .env
docker compose --profile tools run --rm migrate
docker compose up --build app
```

首次启动需要下载模型，耗时取决于网络。Compose 使用三个命名卷分别持久化运行数据库与上传文件、运行时索引、Hugging Face 模型缓存；服务端口为 `8000`，并固定为一个 worker。

本项目已经完成的 Docker 验收范围如下：

- 文档上传和后台处理成功；
- Hybrid 检索成功；
- 容器重启后数据库记录和索引能够恢复；
- Query 接口已进入生成阶段，但当时未配置 `OPENROUTER_API_KEY`，因此没有实际验证大模型生成答案。

最后一项是未提供外部服务凭据时的预期边界，不是系统故障，也不代表生成答案已经通过 Docker 实测。

## API 示例

### 上传并查询处理状态

```bash
curl -F "file=@manual.txt" http://localhost:8000/api/v1/documents
```

接口返回 HTTP 202，例如：

```json
{"document_id":"DOCUMENT_ID","job_id":"JOB_ID","status":"queued"}
```

轮询任务与文档状态：

```bash
curl http://localhost:8000/api/v1/ingestion-jobs/JOB_ID
curl http://localhost:8000/api/v1/documents/DOCUMENT_ID
```

同一上传接口还支持 `.md`、`.markdown`、文本型 `.pdf` 和 `.docx`，单文件上限默认 20 MiB。

### 检索

`method` 可选 `dense`、`bm25`、`hybrid`、`reranker`，`top_k` 范围为 1–100，默认值为 10：

```bash
curl -X POST http://localhost:8000/api/v1/search \
  -H "Content-Type: application/json" \
  -d '{"question":"How do I reset the controller?","method":"hybrid","top_k":5}'
```

结果包含 `document_id`、`chunk_id`、`original_filename`、原文 `text`、`start_char`、`end_char`、`score` 和 `rank`。固定 Reranker 配置要求 CUDA；CPU-only 环境调用该方法时会明确返回服务不可用，不会静默换成其他模型或方法。

### 问答

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question":"What recovery procedure does the manual specify?"}'
```

问答固定使用 Dense 检索，最多选择 5 篇唯一文档、每篇 1 个最高排名分块。响应包含 `answer`、`citations`、`insufficient_context` 和 token/cost `usage`。调用需要配置 `OPENROUTER_API_KEY`；未配置时返回 `503 generation_not_configured`，上传和四种检索不受影响。

其他接口：

- `GET /api/v1/documents`：文档列表；
- `POST /api/v1/documents/{document_id}/retry`：重试失败文档；
- `DELETE /api/v1/documents/{document_id}`：异步删除文档；
- `GET /health/live`：进程存活检查；
- `GET /health/ready`：迁移、空语料和索引就绪检查；
- `GET /api/v1/system/status`：不包含路径或密钥的聚合状态。

## 环境变量与配置

复制示例文件后按需填写：

```bash
cp .env.example .env
```

| 环境变量 | 必需性 | 用途 |
|---|---|---|
| `OPENROUTER_API_KEY` | 仅 `/api/v1/query` 必需 | 调用 OpenRouter；密钥只在请求时从环境读取，不写入数据库、日志、响应或产物。 |
| `ENTERPRISE_RAG_DATABASE_URL` | 可选 | 覆盖 `configs/service.toml` 中的 SQLite URL。 |

服务端口、上传目录、20 MiB 限制、运行时索引路径和队列大小在 `configs/service.toml` 中配置；模型身份、revision、检索参数和评测路径位于其他 `configs/*.toml`。`.env`、运行数据库、数据集、模型缓存和索引均已由 Git/Docker 忽略规则排除。

## 测试

现有自动化测试使用 fake encoder、fake reranker、fake OpenRouter transport、临时数据库和临时索引，正常情况下不访问外部模型服务：

当前测试源码包含 86 个测试函数；pytest 参数化展开后统一收集并执行 94 个测试项。测试数量以 pytest 收集结果为准。

```bash
./.venv/bin/pytest -q
./.venv/bin/python -m pip check
./.venv/bin/python -m compileall -q src scripts tests
./.venv/bin/python -m alembic check
```

为避免耗时和改写固定评测产物，日常验收不需要重新执行 TechQA 全量索引构建或模型评测脚本。

## 项目边界

- 不包含 OCR；扫描版或没有可提取文本的 PDF 会被拒绝。
- SQLite、单进程内队列和全量重建小型运行时语料索引适合本地 MVP，不是分布式生产架构。
- 固定 Cross-Encoder Reranker 要求 CUDA；Docker 默认仅保证 CPU Dense/BM25/Hybrid 能力。
- 答案生成依赖外部 OpenRouter 模型；即使请求参数固定，也不保证输出逐字节一致。
- 当前没有认证、多租户授权、查询历史、复杂前端、Graph RAG 或其他向量数据库。
- TechQA 数据、评测输出、模型、索引、运行数据库与缓存不随 Git 仓库发布，需要按配置和脚本自行生成或通过持久化卷保留。
