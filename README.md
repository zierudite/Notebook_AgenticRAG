# 🤖 Notebook_AgenticRAG

> **企业级 Agentic RAG 系统** —— 基于 LangGraph 编排的多 Agent 协作检索增强生成平台

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.136%2B-green)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.4%2B-orange)](https://langchain-ai.github.io/langgraph/)
[![Milvus](https://img.shields.io/badge/Milvus-2.4%2B-red)](https://milvus.io/)
[![License](https://img.shields.io/badge/License-MIT-yellow)](./LICENSE)

---

## 目录

- [📌 项目概述](#overview)
- [🏗️ 整体架构](#architecture)
- [🛠️ 技术栈](#tech-stack)
- [📁 目录结构](#directory-structure)
- [🧩 核心模块详解](#core-modules)
- [🔄 数据流转全景图](#data-flow)
- [🌐 API 接口文档](#api-docs)
- [📝 Prompt 工程体系](#prompt-engineering)
- [🚀 部署指南](#deployment)
- [✨ 设计亮点与总结](#highlights)

---

## <a id="overview"></a>📌 项目概述

Notebook_AgenticRAG 是一个**企业级 Agentic RAG（Agent-based Retrieval-Augmented Generation）系统**，采用多 Agent 协作架构，通过 LangGraph 实现端到端的智能问答流水线。

### 核心能力

| 能力                    | 描述                                                       |
| :---------------------- | :--------------------------------------------------------- |
| 🧠 **智能意图识别**      | 自动区分闲聊 / 简单问答 / 复杂问答 / 操作指令              |
| 🔀 **查询分解与改写**    | 复杂问题自动拆解为子问题，Multi-Query 策略提升召回         |
| 📄 **多格式文档解析**    | PDF（MinerU）、Word/PPT/TXT（Unstructured）→ Markdown      |
| 🧩 **Parent-Child 分块** | 基于 Markdown 层级的父子块策略，兼顾检索精度与上下文完整性 |
| 🔍 **三段式检索**        | Dense + Sparse 混合召回 → ColBERT 精排 → 格式化输出        |
| 🛡️ **多重质量守护**      | 文档相关性评估 → 幻觉检测 → 实用性评估                     |
| 📡 **SSE 流式输出**      | 实时推送 Agent 思考过程与生成 Token                        |
| ⚡ **异步文档处理**      | Celery + Redis 实现文档解析/向量化异步流水线               |

---

## <a id="architecture"></a>🏗️ 整体架构

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                          用户层 (Client)                                │
│              Web UI / API 调用方 / 第三方集成                            │
└────────────────────────────┬────────────────────────────────────────────┘
                             │ HTTP / SSE
                             ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                     API 网关层 (FastAPI)                                │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐                  │
│  │  /chat       │  │  /chat/stream│  │  /documents  │  /health         │
│  │  (非流式)    │  │  (SSE流式)   │  │  (文档管理)  │                  │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘                  │
└─────────┼──────────────────┼──────────────────┼─────────────────────────┘
          │                  │                  │
          ▼                  ▼                  ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                   Agent 编排层 (LangGraph)                              │
│                                                                         │
│  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐     │
│  │ QueryPreprocess │───▶│   Retrieval     │───▶│  GradeDocuments │     │
│  │     Agent       │    │   Pipeline      │    │     Agent       │     │
│  │ (意图/分解/改写) │    │  (三段式检索)    │    │  (相关性评估)    │     │
│  └─────────────────┘    └─────────────────┘    └────────┬────────┘     │
│                                                         │              │
│  ┌─────────────────┐    ┌─────────────────┐    ┌────────▼────────┐     │
│  │ GradeHallucina- │◀───│   Generator     │◀───│  (路由决策)      │     │
│  │  tion Agent     │    │     Agent       │    │                 │     │
│  │  (幻觉检测)      │    │  (答案生成)      │    │                 │     │
│  └────────┬────────┘    └─────────────────┘    └─────────────────┘     │
│           │                                                             │
│  ┌────────▼────────┐                                                   │
│  │ GradeUtility    │───▶ 最终答案输出                                   │
│  │    Agent        │                                                   │
│  │  (实用性评估)    │                                                   │
│  └─────────────────┘                                                   │
└─────────────────────────────────────────────────────────────────────────┘
          │                  │                  │
          ▼                  ▼                  ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                       服务层 (Services)                                 │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐     │
│  │LLM Service│ │Embedding │ │ Rerank   │ │ ColBERT  │ │ Parser   │     │
│  │(多模型路由)│ │(BGE-M3)  │ │(BGE-Rer) │ │(Late Int)│ │(MinerU)  │     │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘ └──────────┘     │
└─────────────────────────────────────────────────────────────────────────┘
          │                  │                  │
          ▼                  ▼                  ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                       数据层 (Data Layer)                               │
│  ┌────────────────┐  ┌────────────────┐  ┌────────────────┐            │
│  │  PostgreSQL    │  │    Milvus      │  │    Redis       │            │
│  │  (元数据/会话) │  │  (向量存储)    │  │  (进度/缓存)   │            │
│  └────────────────┘  └────────────────┘  └────────────────┘            │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## <a id="tech-stack"></a>🛠️ 技术栈

| 类别             | 技术               | 版本要求             | 用途说明                        |
| :--------------- | :----------------- | :------------------- | :------------------------------ |
| **语言**         | Python             | `>=3.12`             | 主开发语言                      |
| **Web框架**      | FastAPI            | `>=0.136`            | REST API + SSE 流式             |
| **ASGI服务器**   | Uvicorn            | `>=0.30`             | 高性能异步服务器                |
| **Agent编排**    | LangGraph          | `via langchain-core` | 多Agent状态机编排               |
| **LLM集成**      | LangChain          | `>=0.3`              | 模型调用、结构化输出            |
| **LLM Provider** | Qwen / OpenAI      | -                    | 主力/轻量双模型                 |
| **Embedding**    | BGE-M3             | `via FlagEmbedding`  | Dense + Sparse + ColBERT 三合一 |
| **Reranker**     | BGE-Reranker-v2-m3 | `via FlagEmbedding`  | Cross-Encoder 精排              |
| **向量数据库**   | Milvus             | `>=2.4`              | Hybrid Search + Parent-Child    |
| **关系数据库**   | PostgreSQL         | `via asyncpg`        | 文档/会话/消息元数据            |
| **ORM**          | SQLAlchemy         | `>=2.0 (async)`      | 异步数据库操作                  |
| **任务队列**     | Celery + Redis     | `>=5.4 / >=5.0`      | 异步文档处理                    |
| **PDF解析**      | MinerU             | `>=1.3.12`           | 高质量 PDF → Markdown           |
| **配置管理**     | Pydantic Settings  | `>=2.0`              | 环境变量 + .env                 |

---

## <a id="directory-structure"></a>📁 目录结构

```text
Notebook_AgenticRAG/
├── pyproject.toml              # 项目依赖与构建配置 (uv)
├── uv.lock                     # 依赖锁定文件
└── app/                        # 应用主目录
    ├── main.py                 # 🚀 FastAPI 应用入口 + Lifespan 管理
    ├── agents/                 # 🤖 Agent 层 (LangGraph 节点)
    │   ├── query_preprocessor.py   # 查询预处理 Agent (意图/分解/改写)
    │   ├── generator.py            # 答案生成 Agent
    │   └── graders.py              # 评估 Agent 集合 (相关性/幻觉/实用性)
    ├── api/                    # 🌐 API 层
    │   ├── routes/
    │   │   ├── chat.py             # 聊天接口 (非流式 + SSE流式)
    │   │   └── documents.py        # 文档管理接口 (上传/查询/删除)
    │   └── schemas/                # Pydantic 请求/响应模型
    ├── config/                 # ⚙️ 配置层
    │   └── prompts.yaml            # 📝 全量 Prompt 模板 (YAML)
    ├── core/                   # 🧱 核心基础设施
    │   ├── config.py               # Pydantic Settings (全局配置)
    │   ├── exceptions.py           # 自定义异常
    │   └── logger.py               # Loguru 日志配置
    ├── db/                     # 💾 数据库层
    │   ├── models.py               # ORM 模型 (Document/Conversation/Message)
    │   └── session.py              # Async Engine + Session 工厂
    ├── models/                 # 📐 数据模型层 (Pydantic)
    │   ├── document_models.py      # 文档块/元数据/解析结果模型
    │   ├── query_models.py         # 意图/分解/改写/预处理状态模型
    │   └── graph_state.py          # LangGraph 全局 State 定义
    ├── services/               # 🔧 服务层 (业务逻辑)
    │   ├── llm_service.py          # LLM 服务 (多模型路由/降级/流式)
    │   ├── embedding_service.py    # BGE-M3 编码服务
    │   ├── retrieval_pipeline.py   # 三段式检索 Pipeline
    │   ├── vector_db_service.py    # Milvus 向量数据库服务
    │   ├── parser_service.py       # 文档解析服务
    │   └── chunking_service.py     # Parent-Child 分块服务
    ├── tasks/                  # ⚡ 异步任务层 (Celery)
    │   ├── celery_app.py           # Celery 应用配置
    │   └── document_processing.py  # 文档处理任务
    └── utils/                  # 🧰 工具层
        ├── prompt_loader.py        # Prompt YAML 加载器
        └── stream_formatter.py     # LangGraph → SSE 格式转换器
```

---

## <a id="core-modules"></a>🧩 核心模块详解

### 1. Agent 层 — 多 Agent 协作

#### 🔹 QueryPreprocessor Agent
查询预处理器，负责在检索前对用户问题进行智能分析：
- **意图识别**：使用轻量模型（fast）进行意图分类（`CHITCHAT` / `SIMPLE_QA` / `COMPLEX_QA` / `OPERATION`）。
- **查询分解**：使用主力模型（main）拆解复杂问题为多个子问题。
- **查询改写**：Multi-Query 改写，生成 3-5 个不同视角的检索 Query。

#### 🔹 Generator Agent
答案生成器，根据意图类型选择不同策略：
- `CHITCHAT`：不需要文档，直接对话。
- `SIMPLE_QA`：基于检索文档简洁回答。
- `COMPLEX_QA`：综合分析、对比、推理。

#### 🔹 Graders Agent 集合
三重质量守护机制：
1. **DocumentGrader**：评估每个检索文档与问题的相关性，过滤不相关文档。
2. **HallucinationGrader**：检查生成答案是否超出文档范围，发现幻觉。
3. **UtilityGrader**：评估答案是否真正解决用户问题，检测缺失方面。

### 2. 服务层 — 核心业务逻辑

#### 🔹 三段式检索 Pipeline
1. **Phase 1: 混合召回 (Top-100)**
   - Dense(语义) 权重 0.7 + Sparse(BM25) 权重 0.3。
   - Milvus Hybrid Search (WeightedRanker 融合)。
   - 提取 Parent Chunk (上下文补全)。
2. **Phase 2: 精细化重排序 (Top-10)**
   - 方案A: ColBERT (Late Interaction MaxSim)，Token级细粒度匹配。
   - 方案B: BGE-Reranker (Cross-Encoder)，传统精排。
3. **Phase 3: 格式化输出**
   - 综合分数计算、引用来源标注、适配 LangGraph State。

#### 🔹 Parent-Child 分块策略
- **Parent Chunks (~1000 chars)**：按 H1/H2/H3 标题层级切分，保留完整上下文。
- **Child Chunks (~300 chars)**：聚焦单一语义，适合向量 Embedding，关联 `parent_id`。
- **检索逻辑**：Child 精确匹配 → 回溯 Parent 获取完整上下文。

---

## <a id="data-flow"></a>🔄 数据流转全景图

### 流程一：文档入库流程

```mermaid
graph TD
    A[用户上传文件] --> B[POST /api/v1/documents/upload]
    B --> C[保存文件 & 写入 PostgreSQL]
    C --> D[派发 Celery 任务]
    D --> E[1. Parse: MinerU/Unstructured -> Markdown]
    E --> F[2. Chunk: Parent + Child 分块]
    F --> G[3. Embed: BGE-M3 编码]
    G --> H[4. Index: Milvus upsert]
    H --> I[更新 DB 状态为 completed]
```

### 流程二：智能问答流程

```mermaid
graph TD
    A[用户提问] --> B[POST /api/v1/chat]
    B --> C[Node 1: QueryPreprocessor]
    C -->|意图识别/分解/改写| D[Node 2: Retrieval Pipeline]
    D -->|三段式检索| E[Node 3: GradeDocuments]
    E -->|相关性评估| F{是否相关?}
    F -->|No| G[重写 Query 重新检索]
    F -->|Yes| H[Node 4: Generator]
    H -->|生成答案| I[Node 5: GradeHallucination]
    I -->|幻觉检测| J[Node 6: GradeUtility]
    J -->|实用性评估| K[输出 Final Answer + Citations]
```

---

## <a id="api-docs"></a>🌐 API 接口文档

### 基础信息
- **Base URL**: `http://localhost:8000/api/v1`
- **API 文档**: `http://localhost:8000/docs` (Swagger UI)

### 统一响应格式

```json
{
  "success": true,
  "data": { },
  "request_id": "uuid-v4",
  "message": "optional message"
}
```

### 1. 聊天接口

#### 非流式聊天
```http
POST /api/v1/chat
Content-Type: application/json

{
  "query": "公司的年假规定是什么？",
  "conversation_id": "uuid-optional",
  "top_k": 5,
  "temperature": 0.1
}
```

#### 流式聊天 (SSE)
```http
POST /api/v1/chat/stream
Content-Type: application/json
```
**SSE Event Stream 示例:**
```text
data: {"type":"start","data":{"conversation_id":"uuid"}}
data: {"type":"status","data":{"message":"🧠 正在分析意图..."}}
data: {"type":"token","data":{"content":"根据"}}
data: {"type":"done","data":{"message":"Stream completed"}}
```

### 2. 文档管理接口

| 方法     | 路径                               | 描述                           |
| :------- | :--------------------------------- | :----------------------------- |
| `POST`   | `/api/v1/documents/upload`         | 上传文档 (multipart/form-data) |
| `GET`    | `/api/v1/documents`                | 获取文档列表 (支持分页/搜索)   |
| `GET`    | `/api/v1/documents/{id}`           | 获取文档详情                   |
| `GET`    | `/api/v1/documents/{id}/progress`  | 获取处理进度                   |
| `DELETE` | `/api/v1/documents/{id}`           | 删除文档                       |
| `POST`   | `/api/v1/documents/{id}/reprocess` | 重新处理文档                   |

---

## <a id="prompt-engineering"></a>📝 Prompt 工程体系

所有 Prompt 模板集中管理在 `config/prompts.yaml` 中，支持**热更新**。

### Prompt 架构
```yaml
prompts.yaml
├── query_preprocessor/
│   ├── intent_recognition/     # 意图识别
│   ├── query_decomposition/    # 查询分解
│   └── query_rewrite/          # 查询改写
├── graders/
│   ├── document_relevance/     # 文档相关性评估
│   ├── hallucination_check/    # 幻觉检测
│   └── answer_utility/         # 实用性评估
└── generator/
    ├── simple_qa/              # 简单问答生成
    ├── complex_qa/             # 复杂问答生成
    └── chitchat/               # 闲聊生成
```

### 结构化输出约束
所有 Agent 的 LLM 输出均通过 **Pydantic BaseModel** 强制约束 JSON 格式，确保解析稳定性：

```python
# 意图识别输出示例
IntentResponse(
    reasoning="用户询问具体规定，属于简单问答", 
    intent=IntentType.SIMPLE_QA, 
    confidence=0.95
)
```

---

## <a id="deployment"></a>🚀 部署指南

### 环境要求
- **Python**: `>=3.12`
- **Milvus**: `>=2.4`
- **PostgreSQL**: `>=14`
- **Redis**: `>=6.0`

### 快速启动

```bash
# 1. 克隆项目
git clone https://github.com/zierudite/Notebook_AgenticRAG.git
cd Notebook_AgenticRAG

# 2. 安装依赖 (使用 uv)
uv sync

# 3. 配置环境变量
cp .env.example .env
# 编辑 .env 文件，配置 LLM API Key、数据库连接等

# 4. 启动基础设施 (Docker)
docker-compose up -d milvus postgres redis

# 5. 初始化数据库
alembic upgrade head

# 6. 启动 FastAPI 服务
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# 7. 启动 Celery Worker (新终端)
celery -A app.tasks.celery_app worker --loglevel=info
```

### 核心环境变量 (.env)

```ini
# LLM 配置
MAIN_LLM_PROVIDER=dashscope
MAIN_LLM_MODEL=qwen-max
FAST_LLM_MODEL=qwen-plus
LLM_API_KEY=sk-xxx

# Milvus 配置
MILVUS_HOST=localhost
MILVUS_PORT=19530
MILVUS_COLLECTION_NAME=agentic_rag_knowledge

# PostgreSQL 配置
POSTGRES_HOST=localhost
POSTGRES_DB=agentic_rag
```

---

## <a id="highlights"></a>✨ 设计亮点与总结

### 🏆 架构亮点
1. **多 Agent 协作**：6 个专职 Agent 各司其职，通过 LangGraph State 传递数据，职责清晰。
2. **三段式检索**：混合召回 → ColBERT 精排 → 格式化输出，兼顾召回率与精确度。
3. **Parent-Child 分块**：子块精准检索 + 父块完整上下文，解决传统分块的语义割裂问题。
4. **BGE-M3 三合一**：一个模型同时输出 Dense + Sparse + ColBERT 向量，减少模型部署成本。
5. **双模型策略**：主力模型 (main) 处理复杂任务，轻量模型 (fast) 处理简单任务，成本优化。
6. **三重质量守护**：相关性评估 → 幻觉检测 → 实用性评估，层层把关答案质量。
7. **Prompt 热更新**：YAML 集中管理，运行时可热加载，无需重启服务。

### 🔮 可扩展方向
- [ ] 多模态支持（图片/表格理解）
- [ ] 知识图谱增强检索 (GraphRAG)
- [ ] 自适应分块策略（根据文档类型自动调整）
- [ ] 多轮对话上下文管理优化
- [ ] 用户反馈闭环（RLHF）
- [ ] 分布式向量检索（Milvus Cluster）

---

## 📄 License

MIT License

---

> 🎯 **本项目展示了如何构建一个生产级的 Agentic RAG 系统，从文档解析到智能问答的完整链路，涵盖多 Agent 协作、三段式检索、多重质量守护等企业级特性。**