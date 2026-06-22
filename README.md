# SuperMew 项目说明

Agent的项目记录，方便后续持续更新与展示。

[![zread](https://img.shields.io/badge/Ask_Zread-_.svg?style=flat&color=00b0aa&labelColor=000000&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB3aWR0aD0iMTYiIGhlaWdodD0iMTYiIHZpZXdCb3g9IjAgMCAxNiAxNiIgZmlsbD0ibm9uZSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj4KPHBhdGggZD0iTTQuOTYxNTYgMS42MDAxSDIuMjQxNTZDMS44ODgxIDEuNjAwMSAxLjYwMTU2IDEuODg2NjQgMS42MDE1NiAyLjI0MDFWNC45NjAxQzEuNjAxNTYgNS4zMTM1NiAxLjg4ODEgNS42MDAxIDIuMjQxNTYgNS42MDAxSDQuOTYxNTZDNS4zMTUwMiA1LjYwMDEgNS42MDE1NiA1LjMxMzU2IDUuNjAxNTYgNC45NjAxVjIuMjQwMUM1LjYwMTU2IDEuODg2NjQgNS4zMTUwMiAxLjYwMDEgNC45NjE1NiAxLjYwMDFaIiBmaWxsPSIjZmZmIi8%2BCjxwYXRoIGQ9Ik00Ljk2MTU2IDEwLjM5OTlIMi4yNDE1NkMxLjg4ODEgMTAuMzk5OSAxLjYwMTU2IDEwLjY4NjQgMS42MDE1NiAxMS4wMzk5VjEzLjc1OTlDMS42MDE1NiAxNC4xMTM0IDEuODg4MSAxNC4zOTk5IDIuMjQxNTYgMTQuMzk5OUg0Ljk2MTU2QzUuMzE1MDIgMTQuMzk5OSA1LjYwMTU2IDE0LjExMzQgNS42MDE1NiAxMy43NTk5VjExLjAzOTlDNS42MDE1NiAxMC42ODY0IDUuMzE1MDIgMTAuMzk5OSA0Ljk2MTU2IDEwLjM5OTlaIiBmaWxsPSIjZmZmIi8%2BCjxwYXRoIGQ9Ik0xMy43NTg0IDEuNjAwMUgxMS4wMzg0QzEwLjY4NSAxLjYwMDEgMTAuMzk4NCAxLjg4NjY0IDEwLjM5ODQgMi4yNDAxVjQuOTYwMUMxMC4zOTg0IDUuMzEzNTYgMTAuNjg1IDUuNjAwMSAxMS4wMzg0IDUuNjAwMUgxMy43NTg0QzE0LjExMTkgNS42MDAxIDE0LjM5ODQgNS4zMTM1NiAxNC4zOTg0IDQuOTYwMVYyLjI0MDFDMTQuMzk4NCAxLjg4NjY0IDE0LjExMTkgMS42MDAxIDEzLjc1ODQgMS42MDAxWiIgZmlsbD0iI2ZmZiIvPgo8cGF0aCBkPSJNNCAxMkwxMiA0TDQgMTJaIiBmaWxsPSIjZmZmIi8%2BCjxwYXRoIGQ9Ik00IDEyTDEyIDQiIHN0cm9rZT0iI2ZmZiIgc3Ryb2tlLXdpZHRoPSIxLjUiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIvPgo8L3N2Zz4K&logoColor=ffffff)](https://zread.ai/icey1287/SuperMew)

## 本地部署

### 1) 环境准备
- Python `3.12+`
- 包管理建议：`uv`（也支持 `pip`）
- Docker / Docker Compose（用于启动 Milvus 依赖）

### 2) 使用 pyproject 安装依赖
在项目根目录执行：

```bash
# 方式 A：推荐（uv）
uv sync

# 运行服务
uv run python backend/app.py
# 或
uv run uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
```

```bash
# 方式 B：pip
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e .

# 运行服务
python backend/app.py
# 或
uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
```

### 3) 创建 `.env` 文件
在项目根目录新建 `.env`，可直接使用下面模板：

```env
# ===== Model =====
ARK_API_KEY=your_ark_api_key
MODEL=your_model_name
BASE_URL=https://your-llm-endpoint/v1

# ===== 本地稠密向量（langchain_huggingface，默认 BAAI/bge-m3）=====
EMBEDDING_MODEL=BAAI/bge-m3
EMBEDDING_DEVICE=cpu
DENSE_EMBEDDING_DIM=1024

# ===== Rerank (可选，不配则自动降级) =====
RERANK_MODEL=your_rerank_model
RERANK_BINDING_HOST=https://your-rerank-host
RERANK_API_KEY=your_rerank_api_key

# ===== Milvus =====
MILVUS_HOST=127.0.0.1
MILVUS_PORT=19530
MILVUS_COLLECTION=embeddings_collection

# ===== Database / Cache =====
DATABASE_URL=postgresql+psycopg2://postgres:postgres@127.0.0.1:5432/langchain_app
REDIS_URL=redis://127.0.0.1:6379/0

# ===== Auth =====
JWT_SECRET_KEY=replace-with-strong-random-secret
ADMIN_INVITE_CODE=supermew-admin-2026
JWT_ALGORITHM=HS256
JWT_EXPIRE_MINUTES=1440
PASSWORD_PBKDF2_ROUNDS=310000

# ===== BM25 稀疏统计持久化（默认 data/bm25_state.json，可改路径）=====
# BM25_STATE_PATH=/path/to/bm25_state.json

# ===== Tools （可选）=====
AMAP_WEATHER_API=https://restapi.amap.com/v3/weather/weatherInfo
AMAP_API_KEY=your_amap_api_key

```

### 4) Docker 部署（数据库 + 缓存 + 向量库）
当前仓库的 `docker-compose.yml` 同时承载业务依赖与 Milvus 依赖：
- 业务依赖：`postgres`、`redis`
- 向量依赖：`etcd`、`minio`、`standalone`、`attu`

```bash
# 启动向量库依赖
docker compose up -d

# 查看服务状态
docker compose ps

# 查看日志（可选）
docker compose logs -f standalone
```

端口说明：
- PostgreSQL：`5432`
- Redis：`6379`
- Milvus：`19530`
- Milvus 健康检查：`9091`
- MinIO API：`9000`
- MinIO Console：`9001`
- Attu：`8080`

### 5) 启动应用并访问
在 Milvus 启动后，运行后端应用：

```bash
uv run uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
```

浏览器访问：
- 前端页面：`http://127.0.0.1:8000/`
- API 文档：`http://127.0.0.1:8000/docs`

## 项目概览
- **核心能力**：
  - LangChain Agent + 自定义工具。
  - 文档上传后执行三级滑动窗口分块，叶子分块向量化写入 Milvus，父级分块写入 PostgreSQL。
  - 用户注册/登录、JWT 鉴权、基于角色的 RBAC 权限控制（admin/user）。
  - 会话记忆与摘要，聊天与历史记录落地 PostgreSQL，并引入 Redis 缓存热点会话与父文档。
  - Plan-and-Execute 架构：自主规划 → 执行 → 反思 → 重规划 → 完成，支持复杂多步骤任务。
  -  多 Agent 协作架构：智能路由器分发任务，专家 Agent 通过统一接口协作执行。
  -  记忆系统：短期/长期/向量化记忆。
- **运行形态**：FastAPI 后端 + 纯前端（Vue 3 CDN 单页）+ Milvus 向量库。

## 关键创新点
- **混合检索落地**：稠密向量 + BM25 稀疏向量，Milvus Hybrid Search + RRF 排序，兼顾语义与词匹配。
- **Jina Rerank 接入**：Hybrid/Dense 召回后进行 API 级精排，支持返回 `rerank_score` 并在前端可视化。
- **双向降级**：稀疏生成或 Hybrid 调用失败时自动降级为纯稠密检索，提升稳定性。
- **流式输出（Streaming）**：后端基于 `agent.astream(stream_mode="messages")` 逐 token 推送，前端 SSE + ReadableStream 实现打字机效果。
- **实时 RAG 过程可视化**：检索过程在模型"思考中"阶段就开始展示，通过 `asyncio.Queue` + 后台任务架构实现工具执行期间的实时推送。
- **回答终止功能**：前端 `AbortController` + 后端 `StreamingResponse` 支持用户随时中断正在生成的回答。
- **会话摘要记忆**：自动摘要旧消息并注入系统提示，维持上下文且控制 token。
- **文档处理链路**：上传 → 切分 → 稠密/稀疏向量同步生成 → Milvus 入库，支持重复上传自动清理旧 chunk。
- **BM25 统计持久化**：`词表 + 文档频次 df + 文档数 N` 落盘到 `data/bm25_state.json`，入库时增量增加、删除/覆盖上传前按文件名从 Milvus 拉取 chunk 文本后增量扣减，与向量库同步；`embedding_service` 在 API 与检索模块间单例共享。
- **三级分块 + Auto-merging**：L1/L2/L3 三层滑窗切分；检索时优先召回 L3，满足阈值后自动合并到父块（L3->L2->L1）。
- **Leaf-only 向量化存储**：仅叶子分块写入 Milvus，父块写入 DocStore，减少向量冗余并保留上下文聚合能力。
- **工具可扩展**：天气查询示例 + 知识库检索，便于按需增添第三方 API 或企业数据源。
- **RAG 过程可观测**：记录检索、评分、重写与来源信息，前端可展开查看每一步细节。
- **查询重写体系**：Step-Back 与 HyDE 两种扩展方式 + 路由选择，必要时触发重写检索。
- **相关性评分门控**：基于结构化输出的 `grade_documents` 判断是否需要重写检索。
- **实时思考链路展示**：通过 `asyncio` 事件循环穿透技术，实现 Agent 在执行 RAG、评分、重写等同步工具时，实时向前端推送思考步骤（Searching -> Grading -> Rewriting），彻底解决"静默思考"问题。
- **Phase 1：Plan-and-Execute 规划架构**：基于 LangGraph 状态机实现「规划→执行→反思→重规划→完成」闭环；条件路由支持动态决策，`max_iterations` 防死循环；护栏系统提供输入/输出/Token 三层安全防护。
- **Phase 1：任务规划引擎**：LLM + Pydantic 结构化输出生成可执行的子任务计划；支持 `plan()` 首次规划和 `replan()` 动态调整；`GoalChecker` 精确判断目标完成度。
- **Phase 1：多层次记忆集成**：短期记忆（滑动窗口 + 摘要压缩）+ 长期记忆（关键词 + 重要性评分 + 过期机制 + 文件持久化），在 Plan-Execute 流程中自动注入上下文。
- **Phase 2：统一 Agent 接口规范**：定义 `BaseExpertAgent` 抽象基类（`can_handle` / `execute` / `get_info`），所有专家 Agent 遵循统一契约，支持动态扩展。
- **Phase 2：智能路由器 v2**：规则优先 + LLM 兜底的混合任务分类策略，支持 4 类路由（knowledge / plan / hybrid / unknown）；内置多层回退机制保证容错。
- **Phase 2：适配器模式**：非侵入式包装现有 Agent（KnowledgeReActAdapter / PlanExecuteAdapter），保留既有能力的同时接入统一框架，无需修改一行旧代码。
- **Phase 2：记忆桥接层（MemoryBridge）**：统一记忆访问入口，Agent 只需与桥接层交互即可自动完成短期记忆保存/长期记忆检索/执行追踪记录/状态持久化。

## 未来迭代（Todo Lists）

### RAG部分

#### 数据层、Chunk分块

1. 先做文档结构解析，按文档结构做粗拆分，再用递归字符分块兜底，保证打的主题单元不被拆分（2000-3000token）；再用语义分块做精细化拆分，控制单块大小（512-1024token）
2. 代码块、表格、图片特殊处理
3. 实现 ParentDocument/Auto-merging Retriever 策略 --done

#### 召回层

1. BM25的k1和b新增参数扫描
2. RRF额外做BM25和dense的权重，可以通过AB test确定
3. 做一个小型标注集比较dense only、sparse only、hybrid、hybrid + rerank的gold chunk

#### 生成层

1. 子问题分解（CoT、专门的分解小模型、判断分几个子问题）
2. 多文档Refine（一次拼接、串行Refine）
3. 多文档冲突处理（A文档说X，B文档说非X），回答中显式输出“来源存在冲突”

#### 其他

1. 向量嵌入：新增多模态 embedding 能力
2. 搭建 RAG 评估体系
3. Rerank 策略评估（top_k、candidate_k、召回/精排比例）

### 其他能力拓展

1. 开发 SQL assistant Skill
2. 实现暂停功能与人工介入机制 --done
3. 新增问题类型判断，简单问题跳过复杂处理流程
4. 扩展网络搜索能力
5. 支持多步骤规划与任务并行执行 --done (Phase 1: Plan-and-Execute)
6. 搭建路由器节点，由 LLM 自主判断下一步动作 --done (Phase 2: RouterAgent v2)
7. 优化 memory 管理：集成 MemO、LangMem 等方案
8. multi-agent：工具过多，把工具拆分给职责明确的专业化agent，提升工具选择的准确性和整体稳定性 --done (Phase 2: 适配器模式 + 统一接口)
9. 历史记录会话名称可修改
10. 死循环检测与恢复：_is_stuck + attempt_loop_recovery --done (Phase 1: max_iterations 防死循环)

#### Phase 1 新增待办
1. 护栏规则持续补充：扩展敏感词库与 Prompt 注入模式库
2. 规划策略升级：引入并行子任务执行（DAG 调度）
3. 反思优化：支持多维度评估（准确性/完整性/效率），加入 LLM-as-a-Judge
4. 状态持久化：AgentState 支持断点恢复（Redis/PostgreSQL 落盘）

#### Phase 2 新增待办
1. 专家 Agent 池扩展：新增代码生成 Agent、数据分析 Agent、文档处理 Agent
2. 协作链路优化：支持动态编排（不限于预定义的串联/并联）
3. 路由器评估指标：分类准确率、回退触发率、端到端耗时监控
4. Agent 热加载：新增专家 Agent 无需重启服务

### 后端服务建设（本轮已完成）

1. 账号体系与权限体系
- 新增注册登录接口：`/auth/register`、`/auth/login`。
- 新增用户信息接口：`/auth/me`。
- 引入 JWT 鉴权中间能力：请求通过 Bearer Token 识别当前用户。
- 权限隔离：
  - `admin`：可执行文档上传、删除、文档列表查询。
  - `user`：仅可聊天、查询和删除自己的会话历史。

2. 数据库建模与持久化迁移
- 使用 SQLAlchemy 建立核心模型：`User`、`ChatSession`、`ChatMessage`、`ParentChunk`。
- 聊天历史由本地 JSON 迁移到 PostgreSQL。
- 父级分块文档（L1/L2）由本地 JSON 迁移到 PostgreSQL。

3. Redis 缓存策略
- 会话消息缓存：按 `user + session` 维度缓存消息列表。
- 会话列表缓存：按 `user` 维度缓存会话摘要列表。
- 父文档缓存：按 `chunk_id` 缓存父级分块内容。
- 写入/删除后执行缓存失效，保证一致性。

4. 密码安全与兼容
- 新注册用户采用 PBKDF2-SHA256 存储密码哈希（避免 bcrypt 后端兼容问题）。
- 登录校验兼容历史 bcrypt 哈希，支持平滑迁移。

## 目录与架构
- 后端：`backend/`
  - [app.py](backend/app.py)：FastAPI 入口、CORS、静态资源挂载。
  - [api.py](backend/api.py)：聊天、会话管理、文档管理接口。
  - [auth.py](backend/auth.py)：注册登录、JWT 鉴权、权限检查、密码哈希与校验。
  - [database.py](backend/database.py)：数据库引擎与会话工厂、建表入口。
  - [models.py](backend/models.py)：ORM 模型定义（用户、会话、消息、父文档）。
  - [cache.py](backend/cache.py)：Redis JSON 缓存封装。
  - [agent.py](backend/agent.py)：LangChain Agent、会话存储、摘要逻辑。
  - [agent_v2.py](backend/agent_v2.py)：**Phase 1** Plan-and-Execute Agent（规划→执行→反思→重规划→完成，LangGraph 状态机）。
  - [react_agent.py](backend/react_agent.py)：ReAct Agent 重构版（整合工具集 + RAG，新增 LangSmith 追踪）。
  - [planner.py](backend/planner.py)：**Phase 1** 任务规划引擎（`plan()` / `replan()`，Pydantic 结构化输出）。
  - [executor.py](backend/executor.py)：**Phase 1** 子任务执行器（多轮工具调用链，LangSmith 追踪）。
  - [reflection.py](backend/reflection.py)：**Phase 1** 结果反思模块（LLM 评估 + GoalChecker 目标检查）。
  - [guardrails.py](backend/guardrails.py)：**Phase 1** 三层护栏（输入过滤 / 输出过滤 / Token 预算）。
  - [tools.py](backend/tools.py)：天气查询、知识库检索工具。
  - [embedding.py](backend/embedding.py)：本地 HuggingFace 稠密向量（默认 `BAAI/bge-m3`）+ BM25 稀疏向量；BM25 状态持久化与增量更新。
  - [document_loader.py](backend/document_loader.py)：PDF/Word 加载与分片。
  - [parent_chunk_store.py](backend/parent_chunk_store.py)：父级分块仓储（PostgreSQL + Redis，用于 Auto-merging 回取父块）。
  - [milvus_writer.py](backend/milvus_writer.py)：向量写入（稠密+稀疏）。
  - [milvus_client.py](backend/milvus_client.py)：Milvus 集合定义、混合检索；`query_all` 分页查询（单次 `query` 的 `limit` 受服务端上限约束，删除前拉全量 chunk 文本时使用）。
  - [schemas.py](backend/schemas.py)：Pydantic 请求/响应模型。
  - [upload_jobs.py](backend/upload_jobs.py)：上传任务进度管理（线程安全，步骤级状态追踪）。
  - `agent/`：**Phase 2** 多 Agent 统一接口层
    - [base_agent_interface.py](backend/agent/base_agent_interface.py)：统一专家 Agent 接口（`can_handle` / `execute` / `get_info`）。
    - [memory_bridge.py](backend/agent/memory_bridge.py)：记忆桥接层（打通短期/长期记忆、追踪、状态持久化）。
    - [decorators.py](backend/agent/decorators.py)：`@with_memory` 装饰器（自动记忆管理）。
    - `adapters/`：适配器模式包装现有 Agent
      - [knowledge_react_adapter.py](backend/agent/adapters/knowledge_react_adapter.py)：ReAct Agent → 统一接口适配器。
      - [plan_execute_adapter.py](backend/agent/adapters/plan_execute_adapter.py)：Plan-Execute Agent → 统一接口适配器。
  - `multi_agent/`：**Phase 2** 多 Agent 协作
    - [router_agent_v2.py](backend/multi_agent/router_agent_v2.py)：智能路由器 v2（规则+LLM 混合分类，自动回退）。
  - `memory/`：**Phase 3** 记忆系统
    - [short_term.py](backend/memory/short_term.py)：短期记忆（滑动窗口 + 摘要压缩 + Session 隔离）。
    - [long_term.py](backend/memory/long_term.py)：传统长期记忆（关键词 + 重要性评分 + 过期 + 文件持久化）。
    - [long_term_vector.py](backend/memory/long_term_vector.py)：向量化长期记忆（Milvus 语义+关键词混合检索）。
    - [state_manager.py](backend/memory/state_manager.py)：状态持久化管理器。
  - `observability/`：**Phase 3** 可观测性
- 前端：`frontend/`
  - [index.html](frontend/index.html) + [script.js](frontend/script.js) + [style.css](frontend/style.css)：Vue 3 + marked + highlight.js，提供聊天、历史会话、文档上传/删除界面。
- 数据：`data/`
  - `bm25_state.json`：BM25 词表与 `doc_freq` / `total_docs` 等统计（稀疏检索 IDF 与入库、删除同步）。
  - `documents/`：上传文档原文件。
- 向量库：Milvus（可由 `docker-compose` 或自建服务提供）。

## 核心流程

### 1) 项目全链路（端到端）
1. 用户在前端输入问题，调用 `POST /chat/stream`（流式）。
2. FastAPI `api.py` 返回 `StreamingResponse(media_type="text/event-stream")`。
3. LangChain Agent 根据问题类型决定是否调用工具：
  - 天气问题 → `get_current_weather`
  - 知识问答 → `search_knowledge_base`
4. 若命中知识库工具，进入 `rag_pipeline.py` 执行检索工作流，各阶段通过 `emit_rag_step()` 实时推送到前端。
5. 检索结果与 RAG Trace 一起返回，Agent 流式生成最终回答（逐 token 推送）。
6. 前端 ReadableStream 逐块解析 SSE，打字机效果实时渲染。
7. 同时消息持久化到 PostgreSQL，并通过 Redis 缓存加速历史会话回放。

### 2) RAG 全链路（重点）
1. **初次召回**：`retrieve_initial`
  - 调用 `retrieve_documents`。
  - 先按 `chunk_level == 3` 执行 Milvus Hybrid 检索（Dense + Sparse + RRF）。
  - 取更大候选集后走 Jina Rerank 精排。
  - 对召回叶子块执行 Auto-merging（L3->L2->L1），父块从 DocStore 读取。
2. **相关性打分门控**：`grade_documents`
  - 使用结构化输出打分 `yes/no`。
  - `yes` 直接进入生成回答；`no` 进入重写阶段。
3. **查询重写路由**：`rewrite_question`
  - 在 `step_back / hyde / complex` 中选择策略。
  - 生成 `rewrite_query`、`step_back_question`、`hypothetical_doc` 等中间结果。
4. **二次召回**：`retrieve_expanded`
  - 对重写后的查询（或 HyDE 文档）再次检索。
  - 同样执行 L3 召回 + Auto-merging，结果去重后返回上下文。
5. **答案生成**：Agent 结合上下文生成最终回答。
6. **可观测追踪**：返回 `rag_trace`，包括
  - 评分结果与路由决策
  - 重写策略与重写内容
  - 初次/二次检索结果
  - 三级检索与合并信息（`leaf_retrieve_level`、`auto_merge_*`）
  - 检索分数 `score` 与精排分数 `rerank_score`

### 3) 文档入库链路
1. 前端上传 PDF/Word 到 `POST /documents/upload`。
2. 若同名文件已存在：先从 Milvus **分页查询**该文件全部叶子 chunk 的 `text`，对 BM25 统计执行 **increment_remove**，再删除旧向量与父块缓存，避免统计与库不一致。
3. `document_loader.py` 执行三级滑动窗口分块并写入层级元数据（chunk_id / parent_chunk_id / root_chunk_id / chunk_level）。
4. L1/L2 父级分块写入 `parent_chunk_store.py`（DocStore）。
5. L3 叶子分块在 `milvus_writer` 中先对本轮 chunk 文本执行 BM25 **increment_add**（更新 `N`、`df`、总长度并写回 `bm25_state.json`），再经 `embedding.py` 生成 Dense 与 Sparse 向量并写入 Milvus。
6. 后续检索可直接利用新文档参与召回。

### 4) BM25 状态文件（`data/bm25_state.json`）
- **内容**：`version`、全局 `total_docs`（chunk 篇数）、`sum_token_len`、`vocab`（词 → 稀疏维度下标）、`doc_freq`（词 → 文档频次，用于 IDF）。`vocab` 与 `doc_freq` 职责不同：前者定 Milvus 稀疏向量维度，后者定 BM25 统计。
- **增量**：每入库一批叶子 chunk 增加统计；删除文档或覆盖上传前按文件名扣减。词表下标不回收，避免与历史稀疏向量维度冲突。
- **注意**：`data/` 默认被 `.gitignore` 忽略，状态文件通常不落库；若 Milvus 已有数据但状态文件缺失，需清空重导或自行重建统计。

### 5) 会话记忆链路
1. 每轮问答按当前登录用户 + `session_id` 写入 PostgreSQL。
2. 当消息过长时触发摘要压缩，保留长期上下文。
3. Redis 缓存会话列表与会话消息，减少高频读取数据库压力。
4. 前端可通过会话接口读取、删除当前用户自己的历史对话。

## 技术栈
- 后端：FastAPI、LangChain Agents、Pydantic、Uvicorn、SQLAlchemy、PostgreSQL、Redis。
- 向量与检索：Milvus（HNSW 稠密索引 + SPARSE_INVERTED_INDEX 稀疏索引）、RRF 融合、Jina Rerank 精排。
- 嵌入与稀疏：`langchain_huggingface` 本地稠密向量（默认 `BAAI/bge-m3`）；中英混合规则分词 + BM25 手写稀疏向量，统计持久化至 `bm25_state.json`。
- 前端：Vue 3 (CDN)、marked、highlight.js、纯静态部署。
- 工具链：dotenv 配置、requests、langchain_text_splitters、langchain_community.loaders。

## 环境变量
需在仓库根目录或运行环境配置：
- 模型相关：`ARK_API_KEY`、`MODEL`、`BASE_URL`
- 稠密向量：`EMBEDDING_MODEL`、`EMBEDDING_DEVICE`、`DENSE_EMBEDDING_DIM`（需与 Milvus 集合 `dense_embedding` 维度一致）
- BM25 持久化：`BM25_STATE_PATH`（可选，默认 `data/bm25_state.json`）
- Rerank 相关：`RERANK_MODEL`、`RERANK_BINDING_HOST`、`RERANK_API_KEY`
- Milvus：`MILVUS_HOST`、`MILVUS_PORT`、`MILVUS_COLLECTION`
- 数据库缓存：`DATABASE_URL`、`REDIS_URL`
- 鉴权相关：`JWT_SECRET_KEY`、`ADMIN_INVITE_CODE`、`JWT_ALGORITHM`、`JWT_EXPIRE_MINUTES`
- 密码参数：`PASSWORD_PBKDF2_ROUNDS`
- Auto-merging：`AUTO_MERGE_ENABLED`、`AUTO_MERGE_THRESHOLD`、`LEAF_RETRIEVE_LEVEL`
- 工具：`AMAP_WEATHER_API`、`AMAP_API_KEY`

## API 速览
- 鉴权
  - `POST /auth/register`：注册（支持普通用户/管理员邀请码模式）。
  - `POST /auth/login`：登录，返回 Bearer Token。
  - `GET /auth/me`：获取当前登录用户信息。
- 聊天
  - `POST /chat`：聊天（非流式），入参 `message`、`session_id`。
  - `POST /chat/stream`：聊天（流式 SSE），入参同上，返回 `text/event-stream`。
- 会话（用户隔离）
  - `GET /sessions`：列出当前用户会话。
  - `GET /sessions/{session_id}`：拉取当前用户某会话消息。
  - `DELETE /sessions/{session_id}`：删除当前用户会话。
- 文档（管理员权限）
  - `GET /documents`：列出已入库文档及 chunk 数。
  - `POST /documents/upload`：上传并向量化 PDF/Word/Excel。
  - `DELETE /documents/{filename}`：删除指定文档向量数据（会先按文件名分页拉取 chunk 文本并同步扣减 BM25 持久化统计，再删 Milvus）。

## 流式输出与实时检索过程 — 技术细节

#### 1. 跨线程事件调度（Cross-Thread Event Scheduling）
这是一个解决 **"同步工具阻塞异步事件循环"** 问题的关键架构设计，常用于 Python 异步 Web 服务与 CPU 密集型/IO 密集型任务的混合场景。

**痛点**：
FastAPI 运行在单线程的 asyncio Event Loop 上。为了不阻塞主线程，LangChain 通常将同步工具（如 `search_knowledge_base`）放到 `ThreadPoolExecutor` 中运行。但在子线程中，无法直接访问主线程的 `asyncio.Queue`，且 `asyncio.get_event_loop()` 通常会失败。

**解决方案**：
我们采用了 **"Global Loop Capture + Threadsafe Callback"** 模式：

1.  **Loop 捕获 (Main Thread)**:
    在 Agent 开始生成前，主线程调用 `set_rag_step_queue()`。此时我们捕获当前的运行循环：`_RAG_STEP_LOOP = asyncio.get_running_loop()` 并保存为全局变量。
2.  **跨线程发射 (Worker Thread)**:
    当 RAG 工具在子线程运行时，调用 `emit_rag_step()`。
    函数内部使用 `_RAG_STEP_LOOP.call_soon_threadsafe(queue.put_nowait, step_data)`。
3.  **原理**:
    `call_soon_threadsafe` 是 asyncio 唯一允许从其他线程向 Loop 注入回调的方法。它相当于向主 Loop 的"待办事项箱"投递了一个任务（即 `queue.put_nowait`），主 Loop 会在下一次 tick 立即执行它，从而实现数据的平滑流转。

```python
# 核心代码摘要 (tools.py)
def set_rag_step_queue(queue):
    global _RAG_STEP_QUEUE, _RAG_STEP_LOOP
    _RAG_STEP_QUEUE = queue
    # 关键：在主线程捕获 Loop
    _RAG_STEP_LOOP = asyncio.get_running_loop()

def emit_rag_step(icon, label):
    # 关键：从子线程安全调度回主 Loop
    if _RAG_STEP_LOOP and not _RAG_STEP_LOOP.is_closed():
        _RAG_STEP_LOOP.call_soon_threadsafe(
            _RAG_STEP_QUEUE.put_nowait, 
            {"icon": icon, "label": label}
        )
```

### 2. 混合检索（Hybrid Search）深度实现
项目并非简单调用 Milvus 接口，而是手动构建了稀疏-稠密双塔检索：

- **Dense Pathway**：使用 `langchain_huggingface.HuggingFaceEmbeddings`（默认 `BAAI/bge-m3`）生成稠密向量，维度由 `DENSE_EMBEDDING_DIM` 与集合 schema 对齐（默认 1024），向量可做 L2 归一化后与 Milvus `IP` 度量配合。
- **Sparse Pathway**：
    - 在 `embedding.py` 中基于中英混合规则分词（单字中文 + 英文单词）实现 BM25，生成 `{稀疏维度下标: BM25 分数}`，写入 Milvus `SPARSE_FLOAT_VECTOR`。
    - 全局 `N` / `doc_freq` / 平均文档长等统计持久化在 `bm25_state.json`，入库与删除走增量更新；检索与写入共用同一 `embedding_service` 单例。
- **Milvus 融合**：
    - 使用 Milvus 的 `AnnSearchRequest` 同时发起两个请求。
    - **RRFRanker (Reciprocal Rank Fusion)**: 采用 `k=60` 的倒数排名融合算法，将两路召回结果无参数化地合并，避免了加权求和中调节 `alpha` 参数的困难。

### 3. 前端 "Thinking State Machine"
前端 `script.js` 维护了一个微型状态机来处理通过 SSE 传回的复杂混合流：

1.  **Idle**: 等待用户输入。
2.  **Thinking (Initial)**: 收到请求，创建消息气泡，`isThinking=true`，显示默认动画。
3.  **Thinking (Active RAG)**: 收到 `type: rag_step` 事件。
    - 状态机保持 `isThinking=true`。
    - 动态更新 Header 文字（如 "正在重写查询..."）。
    - 向 `ragSteps` 数组追加步骤，触发 Vue 列表渲染。
4.  **Streaming**: 收到第一个 `type: content` 事件。
    - **立即切换**: 设置 `isThinking=false`。
    - 并不销毁气泡，而是隐藏思考 header，开始在同一气泡内追加 Markdown 文本。
    - 这样实现了从"思考"到"回答"的无缝视觉过渡，没有突兀的 UI 抖动。

## 整体架构

```
用户发送消息
    │
    ▼
POST /chat/stream → StreamingResponse(text/event-stream)
    │
    ▼
chat_with_agent_stream()
    │
    ├── 创建统一输出队列 (asyncio.Queue)
    ├── 设置 _RagStepProxy → emit_rag_step() 的输出直接入队
    ├── 启动 _agent_worker 后台任务 (asyncio.create_task)
    │     └── agent.astream(stream_mode="messages") 逐 token 产出
    │           ├── AIMessageChunk (文本) → {"type": "content"} 入队
    │           └── tool_call_chunks (工具调用) → 跳过
    │
    └── 主循环：await output_queue.get() → yield SSE
          ▲
          │ (并发) RAG 工具在线程池中执行
          │ emit_rag_step() → loop.call_soon_threadsafe → 入队
          │ {"type": "rag_step"} 立即从队列取出并推送到前端
```

### 后端实现

#### 1) 流式生成 (`agent.py`)
- 使用 LangGraph `agent.astream(stream_mode="messages")` 获取逐 token 的 `AIMessageChunk`。
- 过滤 `tool_call_chunks`，只转发文本内容给前端。
- **关键设计**：Agent 流式循环运行在 `asyncio.create_task` 后台任务中，主生成器只负责从统一 `output_queue` 取事件并 yield。这样 RAG 步骤在工具执行期间（agent 阻塞等待工具返回时）仍然可以实时推送到前端。

#### 2) 实时 RAG 步骤推送 (`tools.py` + `rag_pipeline.py`)
- `emit_rag_step(icon, label, detail)` 通过 `asyncio.get_event_loop().call_soon_threadsafe()` 将步骤从同步线程安全地推送到异步队列。
- `_RagStepProxy` 代理对象将原始 step dict 包装为 `{"type": "rag_step", "step": {...}}` 后放入统一输出队列，**无需额外 relay 任务**。
- `rag_pipeline.py` 在每个关键节点发射步骤：
  - `retrieve_initial` → "正在检索知识库..."
  - `grade_documents` → "正在评估文档相关性..."
  - `rewrite_question` → "正在重写查询..."（含策略选择）
  - `retrieve_expanded` → "使用扩展查询重新检索..."

#### 3) SSE 协议格式
每个事件格式：`data: {JSON}\n\n`，类型字段：
- `content`：文本 token（打字机效果）
- `rag_step`：实时检索步骤（`{icon, label, detail}`）
- `trace`：完整 RAG 追踪信息（回答完成后发送）
- `error`：错误信息
- `[DONE]`：流结束标记

#### 4) StreamingResponse 配置 (`api.py`)
```python
StreamingResponse(
    event_generator(),
    media_type="text/event-stream",
    headers={
        "Cache-Control": "no-cache, no-store, must-revalidate",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",  # 禁用 Nginx 缓冲
    },
)
```

### 前端实现

#### 1) ReadableStream 解析 (`script.js`)
- 使用 `response.body.getReader()` + `TextDecoder` 逐块读取。
- 手动按 `\n\n` 分割 SSE 事件，解析 `data: ` 前缀后的 JSON。
- `content` 事件追加到消息文本；`rag_step` 事件追加到检索步骤数组并同步更新思考状态文字。

#### 2) 思考气泡二合一
- 发送消息后立即创建带 `isThinking: true` 的气泡，显示跳动圆点 + 动态文字。
- 收到 `rag_step` 时，`thinkingLabel` 更新为当前步骤（如"正在检索知识库..."）。
- 收到第一个 `content` token 时，`isThinking = false`，同一气泡无缝切换为正常文本流。
- **不存在两个分离的气泡**，从思考 → 检索 → 回答全程在同一个气泡内完成。

#### 3) Vue 3 响应式注意事项
- 通过 `this.messages[botMsgIdx]` 索引访问（而非缓存对象引用），确保拿到 Vue 的 reactive proxy。
- `ragSteps` 数组通过 `push()` 触发响应式更新。

### 终止功能

#### 前端
- 发送按钮在 `isLoading` 期间切换为红色终止按钮（`v-if/v-else`）。
- 点击调用 `AbortController.abort()`，取消正在进行的 `fetch` 请求。
- 捕获 `AbortError`，在气泡中显示"(已终止回答)"。

#### 后端
- FastAPI 的 `StreamingResponse` 在客户端断开连接（如浏览器触发 `abort()` 或关闭标签页）时，会检测到 socket 断开。
- Python 的生成器协议会向响应生成器抛出 `GeneratorExit` 异常。
- **实现细节**：采用**主动防御式编程**，显式捕获 `GeneratorExit` 并执行 `agent_task.cancel()`。
- **为什么不依赖框架自动取消？**：虽然 Starlette/FastAPI 拥有基于 `BaseHTTPMiddleware` 的级联取消机制（Cascading Cancellation），但在复杂的后台任务结构或特定中间件配置下，取消信号可能延迟或在传递链中丢失。显式调用 `.cancel()` 提供了**确定性的资源回收**保证。
- **即时止损原理**：`agent_task.cancel()` 会立即在任务挂起点注入 `asyncio.CancelledError`。对于流式 LLM 请求，这会触发 `httpx` 关闭 TCP 连接。服务端（OpenAI 等）检测到 client 掉线后会立即停止推理，从而实现**真正的 Token 节省**。

## Phase 1：Agent 核心规划引擎（Plan-and-Execute）

在已有的 ReAct 模式（单轮工具调用 + RAG）基础上，新增了 **Plan-and-Execute** 架构，让 Agent 具备自主规划、执行、反思与动态调整的能力。

### 整体架构

```
用户目标
    │
    ▼
┌─────────────────────────────────────────────────────┐
│              Plan-and-Execute 状态机                   │
│                                                       │
│  START ──► plan_node ──► execute_node ──► reflect_node  │
│               ▲                           │            │
│               │              ┌────────────┼────────┐   │
│               │              │            │        │   │
│           replan_node   execute      replan    complete │
│               │          (继续执行)  (重规划)  (完成)  │
│               │              │            │        │   │
│               └──────────────┘            │        │   │
│                                           ▼        │   │
│                                       complete_node │   │
│                                           │        │   │
│                                           ▼        │   │
│                                          END        │   │
└─────────────────────────────────────────────────────┘
```

### 节点职责

| 节点 | 触发条件 | 核心行为 |
|------|---------|---------|
| `plan_node` | 首次执行 | 调用 `TaskPlanner.plan()` 将用户目标拆解为子任务列表，初始化 `iteration=1` |
| `execute_node` | 规划完成或继续执行 | 从计划中取出当前步骤，调用 `SubTaskExecutor.execute_sub_task()` 执行，支持多轮工具调用 |
| `reflect_node` | 子任务完成 | LLM 评估结果质量（分数/通过/需重规划）；若全部完成，调用 `GoalChecker` 检查目标完成度 |
| `replan_node` | 反思判定需重规划 | 调用 `TaskPlanner.replan()` 基于已有结果调整剩余计划，`iteration += 1` |
| `complete_node` | 目标达成或达到最大迭代 | 汇总所有子任务结果，LLM 生成连贯的最终回答 |

### 条件路由机制

```python
def _should_continue(self, state: AgentState) -> str:
    status = state.get("status", "")
    iteration = state.get("iteration", 0)
    
    if iteration >= self._max_iterations:
        return "complete"  # 防死循环：强制完成
    
    if status == "executing":   return "execute"     # 继续执行下一子任务
    if status == "planning":    return "replanning"   # 需要重规划
    if status == "completing":  return "complete"     # 进入汇总阶段
    if status == "failed":      return "failed"       # 失败退出
```

### 关键模块

#### 1. 任务规划引擎（[planner.py](backend/planner.py)）
- **`plan(goal, context, completed_tasks)`**：首次规划，生成 `Plan` 对象（含 `SubTaskPlan` 列表）。
- **`replan(goal, current_plan, execution_results, failed_task_id)`**：重规划，基于已完成/失败的任务调整后续计划。
- 使用 Pydantic `BaseModel` 强制 LLM 输出结构化计划（`id` / `description` / `dependencies`）。

#### 2. 子任务执行器（[executor.py](backend/executor.py)）
- 支持多轮工具调用：LLM 自主选择工具 → 执行 → 观察结果 → 继续或结束。
- 集成 LangSmith `@traceable` 装饰器，每次调用自动上报追踪数据。
- 记录 `ExecutionResult`（`task_id` / `success` / `result` / `duration_ms`）。

#### 3. 反思模块（[reflection.py](backend/reflection.py)）
- **`reflect(sub_task, execution_result, goal)`**：输出 `ReflectionResult`（`passed` / `score` / `need_replan` / `suggestions`）。
- **`GoalChecker.check(goal, completed_results)`**：判断整体目标是否达成，返回 `completed` + `progress` + `reason`。
- 支持纯规则模式（`use_llm=False`）做快速检查。

#### 4. 护栏系统（[guardrails.py](backend/guardrails.py)）
- **InputGuardrail**：敏感词检测（中英文正则）、Prompt 注入检测（已知注入模式库）、内容合规检查。
- **OutputGuardrail**：API Key / 令牌泄露检测、系统指令泄露检测、不安全 URL/代码检测。
- **TokenBudget**：用户粒度配额管理（`daily_limit` / `monthly_limit`），实时消耗跟踪，超出自动拒绝（429）。

#### 5. Agent 状态管理（[state.py](backend/state.py)）
- `AgentState`（`TypedDict`）：轻量级运行时状态，含 `goal` / `plan` / `results` / `trace` / `iteration` 等。
- `SubTask`（`BaseModel`）：严格校验的子任务数据模型。
- `create_initial_state()` / `add_trace()`：便捷的初始化和追踪工具函数。

#### 6. 记忆集成
- **短期记忆**（`ShortTermMessage`）：`deque` 滑动窗口（`max_messages` / `max_tokens`），中英文混合 Token 估算，Session 级隔离。
- **长期记忆**（`LongTermMemory`）：关键词提取 + 重要性评分（`preference` / `fact` / `knowledge` 分类），过期机制 + JSON 文件持久化。
- 在 `agent_v2.py` 的 `solve()` 中自动集成：短期记忆提供上下文，长期记忆补充用户历史偏好/事实。

## Phase 2：多 Agent 协作架构

在 Phase 1 单 Agent 规划能力的基础上，进一步构建了 **多 Agent 协作体系**，通过统一的接口规范和智能路由器实现任务分发与协作。

### 整体架构

```
用户请求
    │
    ▼
┌─────────────────────────────────────────────┐
│          智能路由器 (RouterAgent v2)           │
│                                               │
│  ┌─────────────────────────────────────┐      │
│  │         TaskClassifier               │      │
│  │  ┌──────────┐   ┌───────────────┐   │      │
│  │  │ 规则匹配  │   │ LLM 兜底分类  │   │      │
│  │  │ (关键词)  │   │ (小型模型)    │   │      │
│  │  └──────────┘   └───────────────┘   │      │
│  └─────────────────────────────────────┘      │
│            │                                    │
│     ┌──────┼──────────┬──────────┐             │
│     ▼      ▼          ▼          ▼             │
│ knowledge  plan    hybrid    unknown            │
│     │      │          │          │              │
│     ▼      ▼          ▼          ▼              │
│ ReAct   PlanExecute  协作链路   默认回答          │
│ Agent   Agent       (串联执行)                   │
└─────────────────────────────────────────────────┘
```

### 核心设计

#### 1. 统一 Agent 接口（[base_agent_interface.py](backend/agent/base_agent_interface.py)）

所有专家 Agent 必须实现三个核心方法：

```python
class BaseExpertAgent(ABC):
    @abstractmethod
    def can_handle(self, task: str) -> bool:
        """判断是否能处理指定任务"""
    
    @abstractmethod
    async def execute(self, task_data: Dict) -> Dict:
        """执行任务的统一入口"""
    
    @abstractmethod
    def get_info(self) -> Dict:
        """获取 Agent 的能力和状态信息"""
```

配套的 `TaskData` / `ResultData` 数据结构统一输入输出格式，`ResultData` 提供 `create()` 工厂方法自动推断成功/失败状态。

#### 2. 智能路由器 v2（[router_agent_v2.py](backend/multi_agent/router_agent_v2.py)）

**任务分类策略**（规则优先，LLM 兜底）：

| 策略 | 适用场景 | 示例关键词 |
|------|---------|-----------|
| 关键词规则 | 意图明确的简单任务 | "天气"、"计算"、"知识"、"分析" |
| LLM 分类 | 模糊/复杂/多义任务 | 用轻量模型判断 `task_type` 和 `complexity` |
| 默认降级 | 无法分类的任务 | 路由到通用 Agent 或直接 LLM 回答 |

**输出分类**：`TaskClassification` 包含 `task_type`（knowledge / plan / hybrid / unknown）、`complexity`（simple / medium / complex）、`confidence`、`requires_multiple_agents`、`suggested_workflow`。

**回退机制**：当首选 Agent 执行失败时，路由器自动降级到备选 Agent；若全部失败则返回默认回答，保证系统容错。

#### 3. 适配器模式（[adapters/](backend/agent/adapters/)）

- **[KnowledgeReActAdapter](backend/agent/adapters/knowledge_react_adapter.py)**：包装现有 `agent.py` 的 RAG 检索 + 流式输出能力，适配统一接口。适用于知识问答、术语解释、文档查询等场景。
- **[PlanExecuteAdapter](backend/agent/adapters/plan_execute_adapter.py)**：包装 `agent_v2.py` 的 Plan-and-Execute 能力，适配统一接口。适用于分析报告、多步骤任务、复杂规划等场景。

适配器设计原则：
- **非侵入式**：不修改原有 Agent 的任何代码。
- **保留特性**：保留流式输出、RAG 实时步骤推送、工具日志等既有能力。
- **统一追踪**：集成 Tracer 系统，执行日志统一格式。

#### 4. Agent 装饰器（[decorators.py](backend/agent/decorators.py)）

`@with_memory()` 装饰器为 Agent API 端点提供自动记忆管理：

```python
@router.post("/chat")
@with_memory(context_window=20, auto_save=True)
async def chat_api(request: ChatRequest, context: list = None):
    response = await agent.process(context)
    return {"response": response}
```

功能：自动从短期记忆加载上下文、自动保存用户/助手消息、自动将执行经验写入长期记忆（情景记忆），兼容 FastAPI `Request` 对象和 Pydantic 模型。

#### 5. 记忆桥接层（[memory_bridge.py](backend/agent/memory_bridge.py)）

统一的记忆访问入口，Agent 只需与 `MemoryBridge` 交互即可打通所有子系统：

| 方法 | 功能 | 对接子系统 |
|------|------|-----------|
| `add_chat_message()` | 保存对话消息 | ShortTermMemory |
| `get_chat_context()` | 获取对话上下文 | ShortTermMemory |
| `search_long_term()` | 检索长期记忆 | VectorLongTermMemory |
| `record_experience()` | 记录执行经验 | LongTermMemory + Tracer |
| `get_state()` | 获取任务状态 | TaskStateManager |
| `save_state()` | 持久化状态 | TaskStateManager |

#### 6. 执行追踪与可观测性（[observability/](backend/observability/)）

- **[tracer.py](backend/observability/tracer.py)**：自研追踪系统（单例 `Tracer` + 观察者模式），支持 `LogLevel`（DEBUG / INFO / WARNING / ERROR / CRITICAL）和 `LogType`（LLM_CALL / TOOL_CALL / ROUTE_DECISION 等 12 种类型），提供 `@trace` 装饰器和 `trace_context` 上下文管理器。
- **[langsmith_adapter.py](backend/observability/langsmith_adapter.py)**：桥接自研 Tracer → LangSmith 云端，通过环境变量自动配置；提供 `traceable` 装饰器用于 LLM 调用级细粒度追踪。

## 更新日志

### 2026-06-xx Phase 2：多 Agent 协作架构
- **统一 Agent 接口**：定义 `BaseExpertAgent` 抽象基类（`can_handle` / `execute` / `get_info`），所有专家 Agent 遵循统一调用规范。
- **智能路由器 Agent v2**：基于规则+轻量 LLM 的混合任务分类器，支持 `knowledge / plan / hybrid / unknown` 四类路由；内置回退机制，首选 Agent 失败时自动降级。
- **适配器模式包装**：`KnowledgeReActAdapter` 将原有 RAG Agent 包装为统一接口；`PlanExecuteAdapter` 将 Phase 1 的 Plan-Execute Agent 包装为统一接口，实现新旧代码无缝集成。
- **Agent 间协作**：支持多 Agent 串联执行（如知识检索 → 分析推理），统一会话 ID 保证上下文连贯。

### 2026-06-xx Phase 1：Agent 核心规划引擎（Plan-and-Execute）
- **Plan-and-Execute 架构**：基于 LangGraph 状态机构建「规划 → 执行 → 反思 → 重规划 → 完成」的完整 Agent 循环，支持最多 `max_iterations` 次迭代防死循环。
  - `plan_node`：首次规划，将用户目标拆解为子任务序列。
  - `execute_node`：按计划顺序执行每个子任务，支持工具调用链。
  - `reflect_node`：LLM 评估执行结果质量（`score` / `passed` / `need_replan`）。
  - `replan_node`：根据反思结果动态调整后续计划，更新规划次数。
  - `complete_node`：汇总所有子任务结果生成最终回答。
- **任务规划引擎**（`planner.py`）：支持 `plan()` 首次规划和 `replan()` 重规划，Pydantic 结构化输出强制 LLM 输出合规计划。
- **子任务执行器**（`executor.py`）：支持多轮工具调用，集成 LangSmith `@traceable` 追踪，记录每次调用的耗时与结果。
- **反思模块**（`reflection.py`）：LLM 驱动的质量评估 + `GoalChecker` 目标完成度检查，支持精确判断是否全量完成。
- **护栏系统**（`guardrails.py`）：三层安全防护——输入过滤（敏感词/Prompt 注入检测）、输出过滤（泄密/不安全内容检查）、Token 预算（用户粒度配额与实时消耗追踪）。
- **短期记忆集成**：`ShortTermMemory` 滑动窗口管理（`max_messages` / `max_tokens`），自动摘要压缩，Session 级隔离。
- **长期记忆集成**：`LongTermMemory` 关键词+重要性评分检索，过期机制，文件持久化；自动保存高价值用户目标与偏好。

### 2026-04-08 本地嵌入与 BM25 持久化
- **稠密向量**：由兼容 API 改为 `langchain_huggingface` 本地模型（默认 `BAAI/bge-m3`），支持 `EMBEDDING_MODEL` / `EMBEDDING_DEVICE`；Milvus `dense_embedding` 维度与 `DENSE_EMBEDDING_DIM` 对齐（默认 1024）。
- **BM25 统计**：`词表 vocab + 文档频次 doc_freq + 文档数 N` 持久化至 `data/bm25_state.json`（可选 `BM25_STATE_PATH`）；每个叶子 chunk 视为一篇文档，入库时 **increment_add**，删除文档或覆盖上传前按文件名从 Milvus 拉取 chunk 文本后 **increment_remove**；`embedding_service` 在 `api` 与 `rag_utils` 间单例共享，避免写入与检索状态分裂。
- **Milvus 查询**：单次 `query` 的 `limit` 受服务端窗口限制（如 16384），新增 **`query_all`** 分页拉取，供删除/覆盖前取回全文以同步 BM25；修复单次 `limit=100000` 导致的 RPC 报错。
- **说明**：README「环境变量」「文档入库」「混合检索」「数据目录」等已同步为上述行为；`data/` 下 `bm25_state.json` 通常被 git 忽略，空库仅有 Milvus 无状态文件时需自行重建或重导。

### 2026-03-21 后端服务建设升级（认证 + 数据库 + 缓存）
- 新增认证与权限模块：注册、登录、JWT、管理员权限控制。
- 聊天历史从本地 JSON 迁移到 PostgreSQL，按用户隔离会话数据。
- 父级分块存储从本地 JSON 迁移到 PostgreSQL。
- 引入 Redis 缓存会话与父文档，提高读取性能并降低数据库压力。
- API 升级为 Token 驱动，移除前端直接传 `user_id` 的历史模式。
- 文档管理接口收敛到管理员角色，避免普通用户误操作知识库。
- 密码哈希方案升级为 PBKDF2-SHA256，兼容历史 bcrypt 校验。

### 2026-03-13 三级分块与 Auto-merging 升级
- 新增三级滑动窗口分块（L1/L2/L3），并为分块写入层级元数据。
- 存储策略调整为 Leaf-only：仅 L3 叶子块写入 Milvus，L1/L2 写入本地 DocStore。
- Auto-merging 改为从 DocStore 拉取父块，减少向量冗余存储。
- 思考链路新增三级检索与自动合并步骤事件。
- `rag_trace` 新增 `leaf_retrieve_level` 与 `auto_merge_*` 字段，且历史会话读取同样保留这些字段。

### 2026-02-19 RAG 实时思考链路修复
- **问题**：Agent 在执行同步工具（如 `search_knowledge_base`）时，由于运行在线程池中，无法正确获取主线程的 asyncio 事件循环，导致 `emit_rag_step` 事件丢失，前端"思考中"气泡一直静止。
- **修复**：
  1. **Backend (`tools.py`)**：在 `set_rag_step_queue` 中显式捕获主线程的 `loop`。
  2. **Backend (`tools.py`)**：更新 `emit_rag_step` 使用捕获的 `_RAG_STEP_LOOP.call_soon_threadsafe` 跨线程调度事件。
  3. **Frontend (`script.js`)**：在发送消息时初始化空的 `ragSteps: []` 数组，确保 Vue 响应式系统能立即追踪后续的 push 操作。
- **效果**：用户提问后，思考气泡内实时跳动显示检索步骤（如"🔍 正在检索知识库..." -> "📊 正在评估文档相关性..."），不再只有静态的"正在思考中..."。


