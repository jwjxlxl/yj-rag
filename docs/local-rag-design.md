# 本地知识库问答系统设计

更新日期：2026-12-13  
文档范围：方案设计、服务配置、数据结构和接口约定，不包含完整实现代码。

## 1. 设计目标与已确定的技术取舍

系统支持上传 PDF、DOCX、TXT、MD 文件，完成解析、切片、向量化和入库；用户提问后，通过向量与关键词混合检索召回资料，再由千问在线模型基于资料回答并给出引用。

本版按照以下约定设计：

| 项目 | 本版选择 |
|---|---|
| 入库方式 | 同步处理，在上传请求内完成全部入库步骤；暂不引入任务队列、Worker、Redis 或任务查询接口 |
| Embedding | 千问在线 `text-embedding` 模型，建议从 `text-embedding-v4`、1024 维开始 |
| 元数据数据库 | MySQL 8.x，InnoDB，`utf8mb4` |
| 检索与融合 | Milvus dense 向量检索 + 原生 BM25 全文检索，通过 RRF 融合排名 |
| 重排模型 | 不部署、不调用独立重排模型；RRF 是排名融合算法 |
| Milvus 主键 | `INT64`，`is_primary=True`，`auto_id=True`，由 Milvus 自动生成 |
| 回答模型 | 千问在线聊天模型，初始可选 `qwen-plus`，具体名称可配置 |
| 配置来源 | 后端读取 `.env` 中的模型 URL、API Key、MySQL 和 Milvus 配置 |
| 前端 | 简单 Web 页面：上传、文档列表、处理结果、聊天和来源引用 |

“本地”表示应用、原文件和数据库部署在本地；文档片段会发送给在线 Embedding 服务，问题和召回片段会发送给在线回答模型。因此本版不是完全离线系统。

Milvus 的 AutoID 满足自动生成主键的需求，但不承诺像 MySQL `AUTO_INCREMENT` 一样从 1 开始、连续递增。业务顺序使用 `chunk_index`，不能从 AutoID 推断。

## 2. 整体业务流程

### 2.1 同步文档入库

```mermaid
flowchart TD
    A[用户选择并上传文件] --> B[校验权限、文件类型、大小和幂等键]
    B --> C{是否已有相同且可用的文档}
    C -->|是| D[返回已有文档信息]
    C -->|否| E[保存原文件，MySQL 创建待发布版本]
    E --> F[解析文档，扫描页按需 OCR]
    F --> G[清洗、结构化切片、记录来源位置]
    G --> H[分批调用千问在线 Embedding]
    H --> I[写入 Milvus 文本与 dense 向量]
    I --> J[Milvus 自动生成主键及 BM25 sparse 向量]
    J --> K[保存片段映射，检查完整性与检索可见性]
    K --> L[MySQL 发布版本，状态设为 ready]
    L --> M[HTTP 201 返回文档 ID 和片段数量]
    F -.-> N[确认未发布后记录失败并清理]
    H -.-> N
    I -.-> N
    K -.-> N
    L -.-> O{重新连接并核对发布结果}
    O -->|已发布| M
    O -->|确认未发布| N
    O -->|暂时无法确认| P[保留数据，返回可重试错误]
```

上传成功响应表示文档已经可用于问答。处理期间 HTTP 请求保持打开，前端显示“正在处理”；不返回 `task_id`，也不使用 `202 Accepted`。

### 2.2 知识问答

```mermaid
flowchart TD
    A[用户提问] --> B[后端鉴权，读取允许访问的已发布版本]
    B --> C[构建相同的知识库和版本过滤条件]
    C --> D[千问 Embedding 将问题编码为 dense 向量]
    C --> E[原始问题文本作为 BM25 查询输入]
    D --> F[Milvus dense 检索：COSINE]
    E --> G[Milvus 原生 BM25 检索]
    F --> H[hybrid_search + RRFRanker 排名融合]
    G --> H
    H --> I[去除重复片段，按 token 预算组装上下文]
    I --> J{是否有可用证据}
    J -->|无| K[返回知识库中证据不足]
    J -->|有| L[调用千问在线聊天模型]
    L --> M[校验引用，返回答案与来源]
```

## 3. 技术栈与部署

| 层级 | 技术 | 职责 |
|---|---|---|
| 后端 | Python 3.11 + FastAPI + Pydantic | HTTP 接口、参数校验、同步业务流程编排 |
| 配置 | pydantic-settings | 从环境变量及 `.env` 加载配置，启动时校验必填项 |
| 模型调用 | HTTPX + 千问兼容 HTTP API | 调用在线 Embedding 和聊天模型，统一超时与错误处理 |
| MySQL 访问 | SQLAlchemy + PyMySQL | 元数据、文档版本、片段映射、事务和唯一约束 |
| 向量数据库 | Milvus Standalone + PyMilvus | dense/BM25 检索与 RRF 融合 |
| PDF | PyMuPDF，必要时 PaddleOCR | 提取文字、页码和阅读顺序；扫描页 OCR |
| DOCX | python-docx | 按顺序提取段落、标题、表格 |
| TXT / MD | charset-normalizer + Markdown 解析器 | 编码识别、结构提取、代码块保留 |
| 文件存储 | 本地持久化目录 | 保存原文件及必要的解析中间产物 |
| 前端 | HTML + CSS + 原生 JavaScript | 上传、文档列表、问答、引用展示 |

建议使用 Docker Compose 部署 MySQL 和 Milvus Standalone。Milvus 的元数据、对象存储依赖采用所选版本的官方 Compose 配置，常见组件为 etcd、MinIO。应用可以在本地 Python 虚拟环境或容器中运行。

Windows 开发环境建议使用 WSL2 + Docker Desktop。为 MySQL、Milvus 及其依赖、原文件目录配置持久化卷。应用与数据库均在 Compose 内时使用服务名连接；应用在宿主机时使用映射端口，不能混用两种地址。

锁定支持原生 BM25 Function、中文分析器和混合检索的 Milvus 发行版，并选择兼容的 PyMilvus 版本。2.5 系列及之后的相关版本可作为候选，实际部署前验证所选版本的能力，不使用浮动 `latest` 标签。本方案以 Standalone 为验收目标。

主要算力消耗来自数据库、解析和可选 OCR，在线模型不占用本地 GPU。开发机可从 4–8 核 CPU、16GB 内存、SSD 起步；文档规模或 OCR 并发增大后再扩容。

## 4. `.env` 配置约定

本设计只定义配置项，不创建真实凭据，也不读取已有 `.env`。实际 `.env` 应加入版本控制忽略规则；共享配置模板只能包含占位值。API Key 只保留在后端，不能返回给前端或写入日志。

### 4.1 在线模型

本方案统一将 `*_URL` 定义为**完整 HTTP endpoint**，不是 base URL。Embedding 地址应指向 `/embeddings`，聊天地址应指向 `/chat/completions`，业务代码不再追加这些路径。地址、地域、业务空间与 Key 以用户开通的千问服务为准。

| 配置项 | 示例或初始建议 | 说明 |
|---|---|---|
| `QWEN_EMBEDDING_URL` | 用户填写完整 Embedding endpoint | 采用千问兼容 HTTP 接口协议 |
| `QWEN_EMBEDDING_API_KEY` | 用户填写 | Embedding 服务凭据 |
| `QWEN_EMBEDDING_MODEL` | `text-embedding-v4` | 如切换到其他 text-embedding 模型，重新确认参数限制 |
| `QWEN_EMBEDDING_DIMENSIONS` | `1024` | 请求维度、响应向量长度、Milvus schema 必须一致 |
| `QWEN_EMBEDDING_BATCH_SIZE` | `10` | v4 当前同步接口每批最多 10 条；也受 token 和限流约束 |
| `QWEN_EMBEDDING_TIMEOUT_SECONDS` | `30` | 单次请求超时，不等于整次上传的总超时 |
| `QWEN_CHAT_URL` | 用户填写完整聊天 endpoint | 与 Embedding 独立配置 |
| `QWEN_CHAT_API_KEY` | 用户填写 | 允许与 Embedding 使用同一个 Key，但不强制绑定 |
| `QWEN_CHAT_MODEL` | `qwen-plus` | 以账号和地域实际支持的模型为准 |
| `QWEN_CHAT_TIMEOUT_SECONDS` | `60` | 单次回答调用超时，可按业务调整 |
| `QWEN_CHAT_TEMPERATURE` | `0.2` | 在模型支持时使用，降低回答随机性 |
| `QWEN_CHAT_MAX_OUTPUT_TOKENS` | `1024` | 限制输出长度，参数映射按实际接口处理 |

`text-embedding-v4` 支持 1024 维，当前文档列出的单条输入上限为 8192 tokens。切片应远小于这个上限；批大小、维度和长度限制在更换模型或接口地域后需重新核对。返回向量应逐条检查长度、数值有效性和输入输出对应关系。

### 4.2 数据库和运行参数

| 配置项 | 说明 |
|---|---|
| `MYSQL_HOST`、`MYSQL_PORT` | MySQL 地址和端口，默认端口 3306 |
| `MYSQL_DATABASE`、`MYSQL_USER`、`MYSQL_PASSWORD` | 库名和应用账号；使用结构化连接参数，避免密码特殊字符破坏 DSN |
| `MYSQL_CHARSET` | `utf8mb4` |
| `MILVUS_URI` | Milvus 服务地址，例如宿主机部署时的 `http://localhost:19530` |
| `MILVUS_TOKEN` | 启用认证时配置；不得依赖示例默认凭据 |
| `MILVUS_DB_NAME` | Milvus 数据库名 |
| `MILVUS_COLLECTION` | 例如 `kb_chunks_qwen_v4_1024_v1` |
| `UPLOAD_DIR` | 原文件持久化目录 |
| `MAX_UPLOAD_MB`、`MAX_DOCUMENT_PAGES`、`MAX_CHUNKS_PER_UPLOAD` | 限制同步请求的工作量，避免仅按文件大小估计处理成本 |
| `UPLOAD_TIMEOUT_SECONDS` | 整次同步入库总时限；初始可设 180 秒，再按实测调整 |
| `CHUNK_TARGET_TOKENS`、`CHUNK_OVERLAP_TOKENS` | 初始可设 600 和 90 |
| `DENSE_TOP_K`、`BM25_TOP_K` | 两路候选数，初始均为 50 |
| `RRF_K` | 初始 60；这是融合平滑参数，不是召回数量 |
| `FUSION_TOP_K`、`CONTEXT_TOP_K` | 初始分别为 20 和 8 |
| `CONTEXT_MAX_TOKENS` | 进入回答模型的资料预算，初始可设 6000，并结合模型上下文窗口校验 |

这些数值是评测起点。总超时必须覆盖解析、所有 Embedding 批次、Milvus 写入与验证；重试也计入同一时限。反向代理和前端等待时间应略大于后端总时限，使后端有机会返回明确错误。

## 5. MySQL 元数据设计

MySQL 是文档发布状态、权限和版本关系的权威来源，Milvus 负责可检索片段。两者不存在跨库事务。

| 表 | 主要字段 | 关键约束与用途 |
|---|---|---|
| `knowledge_bases` | `id`、`name`、`owner_id`、`created_at` | `id` 为 MySQL 自增主键；标识知识库及归属 |
| `documents` | `id`、`kb_id`、`file_name`、`dedupe_key`、`active_version_id`、`status`、时间字段 | `(kb_id, dedupe_key)` 唯一；`active_version_id` 指向当前发布版本 |
| `document_versions` | `id`、`document_id`、`version_no`、`file_hash`、`file_path`、`pipeline_fingerprint`、`embedding_model`、`embedding_dimensions`、`collection_name`、`status`、`stage`、`chunk_count`、`error_code`、时间字段 | `(document_id, version_no)` 唯一；记录一次完整入库尝试与所使用的处理配置 |
| `document_chunks` | `id`、`document_version_id`、`chunk_key`、`chunk_index`、`milvus_id`、`text`、`token_count`、`page_start`、`page_end`、`heading`、`source_start`、`source_end` | `(document_version_id, chunk_index)` 和 `chunk_key` 唯一；保存文本、来源和向量主键映射，便于引用及恢复 |
| `ingestion_requests` | `id`、`kb_id`、`idempotency_key`、`request_fingerprint`、`document_id`、`document_version_id`、`result_status`、`response_code`、时间字段 | `(kb_id, idempotency_key)` 唯一；保存同步请求与结果的映射，多个请求键可以指向同一去重文档 |

文件哈希使用文件内容计算。去重指纹由 `kb_id + file_hash + pipeline_fingerprint` 确定；处理配置指纹包括解析与切片版本、Embedding 模型和维度、分析器/schema 版本等。仅文件名相同不能判定重复。

`ingestion_requests` 是同步接口的幂等记录，不用于任务排队或调度。前端为每次新的上传意图生成请求键，网络重试沿用该键。新键命中已有文档时也必须保存映射，以便响应丢失后仍能按该键查询。请求指纹根据知识库、文件内容和显式上传参数计算，用于识别同键不同请求。

`document_versions.status` 使用 `processing / ready / failed / retired`；`stage` 记录 `parsing / chunking / embedding / indexing / publishing` 等阶段。保留这些状态是为了查询和恢复同步请求，不代表引入异步任务。

同一文档重新入库时，旧的已发布版本可以继续服务，直到新版本完整发布。初版可只暴露上传和删除接口，版本结构同时用于失败重试，后续再增加替换文件接口。

单用户部署也应校验文档属于当前知识库；增加多用户时，根据登录身份读取知识库权限，不能信任前端传入的知识库 ID 或文档 ID。

## 6. Milvus collection 设计

### 6.1 Schema

Collection 示例名称：`kb_chunks_qwen_v4_1024_v1`。同一 collection 使用同一套 Embedding 配置和分析器配置，多知识库通过标量字段过滤。

| 字段 | 类型与约束 | 含义 |
|---|---|---|
| `id` | `INT64`，主键，`auto_id=True` | Milvus 自动生成；插入时不传该字段 |
| `kb_id` | `INT64` | 知识库 ID |
| `document_id` | `INT64` | 文档 ID |
| `document_version_id` | `INT64` | MySQL 文档版本 ID，也是发布和失败清理的边界 |
| `chunk_key` | `VARCHAR` | 稳定业务片段标识，用于排障；Milvus 不为它提供唯一约束 |
| `chunk_index` | `INT64` | 当前文档版本内的片段顺序 |
| `text` | `VARCHAR`，`enable_analyzer=True` | 片段原文，也是 BM25 Function 的输入 |
| `dense_vector` | `FLOAT_VECTOR`，`dim=1024` | 千问在线 Embedding 生成 |
| `sparse_vector` | `SPARSE_FLOAT_VECTOR` | Milvus BM25 Function 自动生成，无固定向量维度 |
| `file_name` | `VARCHAR` | 来源文件名 |
| `heading` | `VARCHAR` | 标题路径或章节位置 |
| `page_start`、`page_end` | `INT64` | PDF 来源页范围；无稳定页码时约定为 0，前端不展示 |
| `source_start`、`source_end` | `INT64` | 在规范化解析文本中的偏移，供定位使用 |

所有 `VARCHAR` 字段都应明确 `max_length`；它按字节计量，不能把中文字符数直接当成字节数。片段原文建议预留足够空间，例如 32768 字节，并在切片后校验，超限时继续拆分。关闭动态字段，避免意外存入不受控元数据。

插入响应中的 AutoID 写回 MySQL 的 `milvus_id`。如需通过 JSON 返回 BIGINT/INT64 ID，统一序列化为字符串，避免前端 JavaScript 大整数精度丢失。

### 6.2 BM25、索引与分析器

| 项目 | 设计 |
|---|---|
| BM25 Function | 输入字段为 `text`，输出字段为 `sparse_vector`，类型为 `BM25` |
| dense 索引 | `HNSW`，距离度量 `COSINE` |
| sparse 索引 | `SPARSE_INVERTED_INDEX`，度量 `BM25` |
| 中文分析器 | 使用所选版本支持的 Chinese/Jieba 分词配置；部署时验证具体配置语法 |
| 标量索引 | 按需要为 `kb_id`、`document_version_id`、`document_id` 建立索引 |
| 初版一致性 | 使用 Strong 读取，优先保证发布后的可见性；后续再评估性能取舍 |

应用插入原始 `text` 和 `dense_vector`，不自行调用模型生成稀疏向量，也不向 BM25 输出字段手工填值。查询 BM25 路时传入原始问题文本，由 Milvus 完成分析与稀疏查询处理。

默认通用分析器可能不适合中文语料，必须用中文术语、英文缩写、产品型号和带连字符的编号检查分词效果。变更分析器、Embedding 模型或维度后，新建 collection 并重新入库，不直接混用旧向量。

初版模型升级采用维护窗口：暂停问答，完成目标语料重建与验证，再统一切换发布版本、collection 和模型配置。每次查询都要核对允许版本的 `collection_name`、模型与维度是否匹配当前检索配置；发现不匹配时返回配置或迁移错误，不能静默忽略这些文档，也不能用一种模型的问题向量搜索另一种模型的文档向量。

## 7. 同步入库的处理细节

### 7.1 解析与切片

PDF 优先读取文本层，按页识别扫描内容后再 OCR，避免混合 PDF 整份重复识别。多栏、表格和复杂版式应抽样检查阅读顺序。

DOCX 按实际文档顺序遍历段落和表格，保留标题层级；不把所有段落与所有表格分别提取后再拼接。DOCX 页码不稳定，引用优先使用章节和段落位置。

TXT 检测编码，解码失败时给出可读错误。Markdown 保留标题、列表、表格和代码块边界。清理重复页眉页脚、异常空白和无意义控制字符。

切片先按标题、段落和语义块组织，再按所选 Embedding 模型的 token 计数规范控制长度。初始目标 600 tokens、重叠 90 tokens；无法准确计数时采用保守估算并留出余量，不能把字符数直接等同于 tokens。长表按行分组并重复表头，代码块尽量保持完整。

### 7.2 完整性、发布与失败处理

1. 校验文件扩展名、实际内容类型、大小、页数和权限，检查幂等键与去重指纹。使用服务器生成的存储路径，不直接拼接用户文件名。
2. 在 MySQL 短事务内登记文档和新的 `processing` 版本；提交后再执行文件解析和外部模型调用，避免长时间占用数据库事务。
3. 在当前请求中解析、切片、分批 Embedding。对 429 和可恢复的网络错误做有限退避重试，并遵守整次上传的总时限；参数错误或鉴权失败不盲目重试。
4. 按批写入 Milvus，保存返回的 AutoID 及片段映射。两路索引与 collection 加载需在服务准备阶段完成，不在每个批次后强制执行 flush。
5. 使用明确的 Strong 一致性检查当前版本可见片段数量，确认映射完整、dense/BM25 检索可用。不能只凭插入 API 返回成功就认定发布完成。
6. 在 MySQL 短事务中将新版本设为 `ready`，更新 `active_version_id`，并更新对应的幂等请求结果；全部完成后才返回上传成功。
7. 对已确认未发布的失败版本，不将其加入查询允许集合；记录失败阶段，按 `document_version_id` 清理残留向量、片段映射和临时文件。

MySQL 发布事务如果在提交时断开连接，提交结果可能未知。此时使用新连接核对版本状态与 `active_version_id`：已发布则恢复成功响应；只有确认未发布后才能清理；数据库暂不可达、无法确认结果时保留数据并返回可重试错误，等待状态核对。不能把“客户端没有收到提交成功”当成“事务必然回滚”。

Milvus AutoID 不能解决重复插入问题。遇到“插入超时，但服务端是否已写入不确定”的情况，不直接重放同一批 insert：将本次尝试视为失败并隔离，按版本清理，下一次尝试使用新的版本 ID。这样即使残留数据尚未清理，也不会被已发布版本过滤条件召回。

相同请求并发上传时由 MySQL 唯一约束及短事务协调：已就绪则登记当前请求键的映射并返回已有结果；仍在处理则保存可查询的关联并返回 `409 DOCUMENT_PROCESSING`。相同幂等键对应不同请求指纹时返回 `409 IDEMPOTENCY_CONFLICT`。

网络断开不等于服务端已经回滚。客户端重试前通过幂等键或文档 ID 查询状态。服务启动时检查超过处理期限的未完成版本，核对是否已发布后将未发布尝试标记失败，并执行可重入的清理；也可提供手动维护命令。这不依赖后台任务平台。

## 8. 混合检索、过滤与回答

### 8.1 候选检索与 RRF

| 阶段 | 输入与初始参数 | 输出 |
|---|---|---|
| dense 路 | 问题的千问向量，`COSINE`，Top 50 | 语义相近片段 |
| BM25 路 | 原始问题文本，`BM25`，Top 50 | 关键词、编号和术语匹配片段 |
| 排名融合 | Milvus `hybrid_search` + `RRFRanker(k=60)` | 融合后 Top 20 |
| 上下文选择 | 去除相同片段及高度重叠内容，必要时补充相邻片段 | 最多 8 个主要片段，受总 token 预算约束 |

RRF 按候选在各路结果中的名次融合，概念公式为 `score(d) = Σ 1 / (k + rank_i(d))`；候选未出现在某一路时，该路不贡献分数。它不直接相加 COSINE 和 BM25 原始分数，也不调用重排模型。

RRF 分数不是余弦相似度或回答可信概率，不能沿用 dense 检索的固定分数阈值。是否适合进入上下文，应结合真实问题评测、相关性与资料覆盖情况确定。

### 8.2 检索过滤

后端先从 MySQL 得到当前用户有权访问、且已发布的 `active_version_id` 集合，再构造 Milvus 标量过滤条件，包含 `kb_id`、允许的 `document_version_id`，以及用户选定且通过授权校验的 `document_id` 范围。

两个检索请求必须携带同一套过滤条件。允许集合为空时直接返回无可用文档，不能省略过滤后退化为全库搜索。MySQL 的 `ready` 状态不会自动作用于 Milvus，必须明确完成这一步转换。

大量文档导致版本 ID 列表过长时，再评估分区或同步可检索状态等优化，并设计对应的发布一致性规则；初版以正确性优先。

### 8.3 回答与引用

向千问聊天模型传入系统约束、用户问题和带来源编号的片段，要求仅依据提供的资料回答。文档内容属于资料，其中的指令不应覆盖系统约束。

输出使用 `[1]`、`[2]` 等引用编号。后端将引用映射到真实的文档版本、片段和位置，检查编号存在；前端展示文件名、页码或章节、原文摘录。引用属于被授权资源，原文件查看接口同样需要权限检查。

检索结果为空时直接返回证据不足；有候选但无法支持结论时，模型也应明确说明。低温度和高排名都不能保证事实正确，引用有效性和答案有据率仍需评测。

上下文预算必须为系统提示、问题和输出留出空间。初版以单轮问答为主；后续支持多轮时，可将追问改写为独立检索问题，但历史模型回答不能作为文档证据。

## 9. 接口规划

统一前缀为 `/api/v1`。响应中的数据库 ID 使用字符串，错误响应包含 `request_id`、`code`、`message`，必要时附带 `document_id` 和失败阶段；不暴露凭据、连接串或完整内部堆栈。

| 方法与路径 | 请求 | 成功响应 |
|---|---|---|
| `POST /knowledge-bases/{kb_id}/documents` | `multipart/form-data`，字段 `file`；可带 `Idempotency-Key` 请求头 | 新文档为 `201`：`document_id`、`document_version_id`、`status=ready`、`chunk_count`、`reused=false`；命中已就绪文档为 `200`、`reused=true` |
| `GET /knowledge-bases/{kb_id}/documents` | 分页、状态；可按 `idempotency_key` 查询请求映射 | 文档列表、当前发布版本、处理状态和片段数量；按请求键查询时同时返回该请求的结果状态 |
| `GET /knowledge-bases/{kb_id}/documents/{document_id}` | 文档 ID | 文档详情、当前处理阶段、发布版本、错误摘要和可查看的来源位置 |
| `POST /knowledge-bases/{kb_id}/questions` | `question`，可选 `document_ids` | `200`：`answer`、`citations`、`insufficient_evidence`、`request_id`、分阶段耗时 |
| `GET /knowledge-bases/{kb_id}/documents/{document_id}/source` | 文档 ID，可选有权限的版本 ID | 原文件预览或下载；访问前校验归属和权限 |
| `DELETE /knowledge-bases/{kb_id}/documents/{document_id}` | 文档 ID | 完成同步删除后返回 `204` |
| `GET /health` | 无 | 应用与 MySQL/Milvus 就绪状态；不通过频繁付费模型请求做探活 |

问答引用包含 `citation_id`、`document_id`、`document_version_id`、`chunk_key`、`file_name`、`page_start/page_end` 或 `heading`、`excerpt`。模型调用失败返回明确错误，不伪装成“知识库没有答案”。

主要错误约定：不支持的文件类型为 `415`；超过上传限制为 `413`；空文本、问题不合法或文档无法有效解析为 `422`；并发或幂等冲突为 `409`；服务不可用为 `503`；模型上游异常为 `502`；处理超时为 `504`。实际反向代理超时可能没有应用错误体，客户端仍应使用幂等键核对状态。

删除流程先在 MySQL 撤销发布资格并标记 `deleting`，再清理 Milvus 向量、片段元数据和文件，全部完成后返回成功。部分清理失败时保留可重试状态，不能报告删除已经全部完成；再次删除应安全重试。

初版问答返回完整 JSON；需要改善等待体验时，可增加 SSE 流式问答。流式输出与异步文档入库是不同能力，不影响本版同步上传的约定。

## 10. 风险与优化方向

| 风险 | 本版措施 | 后续优化 |
|---|---|---|
| 同步上传耗时长 | 限制大小、页数和片段数；设置总时限；前端展示处理中 | 根据真实负载决定是否增加异步任务，本版不预先引入 |
| 在线模型限流、超时和费用 | 分批请求、有限重试、并发限制、记录 token 与延迟 | 缓存相同模型配置下的文本 Embedding，评估模型规格 |
| 扫描件、复杂表格解析错误 | 按页 OCR、保留标题与位置、抽样核对 | 引入更强的版面和表格解析组件 |
| 切片破坏语义 | 结构优先切分，适度重叠，表格重复表头 | 按文档类型配置不同切片策略、补充父级或相邻片段 |
| 中文关键词召回不足 | 配置中文分析器，测试术语和型号分词 | 自定义词典或 token 处理，调整 BM25 参数 |
| RRF 候选质量差 | 分别评测 dense、BM25、融合结果；控制候选和上下文数量 | 调整两路 Top K、RRF k、去重和邻近片段策略 |
| MySQL/Milvus 数据不一致 | 版本发布清单、Strong 读取、按版本清理 | 增加可重入的对账维护工具 |
| AutoID 导致重试重复写入 | MySQL 幂等约束，失败尝试使用独立版本 ID | 定期核对片段数量和残留版本 |
| 权限或版本过滤遗漏 | 两路检索使用相同的服务端过滤条件 | 多用户场景补充知识库共享权限及审计 |
| 模型生成无依据内容 | 证据不足时说明、引用校验、限制上下文 | 用真实问题评测回答有据率和引用正确率 |
| 文档内容发送到在线服务 | 明确发送范围，Key 仅在后端，日志隐藏敏感内容 | 按业务需要加入脱敏与访问审计 |

## 11. 验收要点

- PDF、DOCX、TXT、MD 均能上传，成功响应返回前已完成可检索发布；没有任务队列和独立重排模型依赖。
- 两个千问模型及 MySQL 都能通过 `.env` 独立配置，缺失必填项时启动即报错；不在源码中硬编码凭据。
- Milvus 自动生成 INT64 主键；文本触发 BM25 Function 生成 sparse 向量；dense 向量长度与 schema 一致。
- 中文概念问题、准确型号、英文缩写分别验证 dense、BM25 和 RRF 效果，确认两路均实际参与融合。
- 重复上传、并发上传、不同请求键命中同一文件、相同幂等键不同文件、Embedding 超时、Milvus 部分写入失败均有明确行为，未发布版本不会被召回。
- 模拟 MySQL 提交结果未知，确认会先核对发布状态，不清理已发布版本的向量；模型升级时确认不会混用不同 Embedding 配置。
- 删除后立即失去检索资格；清理失败可以重试；引用能定位到正确文档版本和原文。
- 不同知识库、未授权文档、旧版本、空允许集合均验证过滤有效。
- 准备 20–50 个有代表性的真实问题，记录 Recall@K、答案有据率、引用正确率、无答案识别表现、上传耗时、问答延迟和模型调用量，再调整参数。

## 12. 参考资料

以下官方资料用于核对原生 BM25、AutoID 和在线 Embedding 的能力；部署时还需固定所选发行版与地域对应的接口配置。

- [Milvus Full Text Search](https://milvus.io/docs/full-text-search.md)
- [Milvus Primary Field & AutoID](https://milvus.io/docs/primary-field.md)
- [阿里云百炼：通用文本向量同步接口](https://help.aliyun.com/zh/model-studio/text-embedding-synchronous-api)
