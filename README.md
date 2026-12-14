# 本地知识库 RAG 后端

Python + FastAPI 服务，采用 MVC 与 Service/Repository 分层，附带无需构建的单页面前端。同步上传 TXT、MD、文本型 PDF、DOCX，完成解析、切片、千问在线 Embedding、Milvus 入库；提供独立检索、独立生成和完整问答接口。

元数据使用 MySQL，向量使用 Milvus AutoID。默认检索为 dense + Milvus 原生 BM25，通过 RRF 融合，不依赖独立重排模型。默认回答使用千问在线模型，本地 Embedding 为可选 Provider。

首次部署与联调请阅读[环境搭建、启动、测试与排错手册](docs/deployment-and-testing-guide.md)，包含 Docker 部署、集中配置和可复制的 curl 测试命令。

## 快速启动

推荐 Python 3.12、MySQL 8.x，以及支持原生 BM25 的 Milvus Standalone。本机开发测试使用 Python 3.12.12 / PyMilvus 2.6.18；目标 Milvus 3.0.7 已通过短文本入库、混合检索和清理专项验证，完整部署验收范围见实现记录。先用对应版本的[官方 Milvus Standalone 部署说明](https://milvus.io/docs/install_standalone-docker-compose.md)准备服务，并为 MySQL 创建应用数据库及账号。

在项目根目录执行，以下使用 PowerShell 路径。启动脚本自身兼容 Python 3.8，会查找并验证已安装的 **Python 3.12**，再创建项目虚拟环境：

```powershell
python scripts/bootstrap.py
```

也可以显式指定解释器：`python scripts/bootstrap.py --python "C:\path\to\Python312\python.exe"`。找不到 Python 3.12 时脚本会明确报错，不会使用默认的 Anaconda 3.8 创建环境。已有不兼容的 `.venv` 会先备份，再建立干净环境；不要仅修改 `pyvenv.cfg` 或替换其中的解释器。

脚本只在 `.env` 不存在时复制模板，**不会覆盖已有 `.env`**。编辑配置，填写 MySQL 信息、Milvus 地址，以及千问 Embedding/聊天模型的 URL 和 Key。两个 URL 都是完整 endpoint，分别以 `/embeddings` 和 `/chat/completions` 结尾。真实 `.env` 已被忽略。

阿里云百炼北京地域的 OpenAI 兼容接口示例如下（将 `YOUR_WORKSPACE_ID` 替换为你的真实业务空间 ID；其他地域使用对应服务域名）：

```dotenv
QWEN_EMBEDDING_URL=https://YOUR_WORKSPACE_ID.cn-beijing.maas.aliyuncs.com/compatible-mode/v1/embeddings
QWEN_CHAT_URL=https://YOUR_WORKSPACE_ID.cn-beijing.maas.aliyuncs.com/compatible-mode/v1/chat/completions
```

本项目直接发送 HTTP 请求，不会像 SDK 自动追加接口路径。百炼的 `/api/v1` 原生接口与 `/compatible-mode/v1` 兼容接口不是同一协议，不能把 `/embeddings` 直接拼到 `/api/v1` 后使用。自定义网关应以它的接口文档为准；Embedding 和聊天使用不同服务时，分别使用各自服务地址。配置校验通过仅代表格式正确，不等于在线调用成功。参考[文本向量接口](https://help.aliyun.com/zh/model-studio/text-embedding-synchronous-api)和[OpenAI 兼容接口](https://help.aliyun.com/zh/model-studio/compatibility-of-openai-with-dashscope)。

启动前可仅校验配置，不连接数据库或调用模型：

```powershell
.\.venv\Scripts\python.exe -c "from app.core.config import Settings; Settings().validate_runtime(); print('Configuration OK')"
```

确认解释器和 pip 指向同一环境：

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip --version
```

两项输出都应显示 Python 3.12。`.python-version` 供支持它的工具使用，不会改变普通 `python` 命令指向的解释器。

```powershell
.\.venv\Scripts\python.exe -m alembic upgrade head
.\.venv\Scripts\python.exe -m uvicorn app.main:create_app --factory --host 127.0.0.1 --port 8000
```

应用启动时检查 MySQL 迁移，并自动创建或验证 Milvus collection、BM25 Function、索引和加载状态。不兼容的已有集合会拒绝启动，不会删除重建。

- 知识库页面：`http://127.0.0.1:8000/`
- Swagger：`http://127.0.0.1:8000/docs`
- 就绪检查：`http://127.0.0.1:8000/api/v1/health/ready`
- 存活检查：`http://127.0.0.1:8000/api/v1/health/live`

Linux/macOS 将解释器路径替换为 `.venv/bin/python`。`requirements.lock` 固定默认在线模型依赖；其他平台应验证包可用性。原始兼容范围保留在 `requirements.txt`，本地模型使用 `requirements-local-embedding.txt`。

### 安装出现 ProxyError 或 tomli 错误

`ProxyError: Cannot connect to proxy` 表示 pip 没有连到包索引，末尾的 `No matching distribution` 不能单独证明包不存在。`tomli; python_version < "3.11"` 同时提示当前解释器低于项目要求。先检查上面的 Python/pip 版本，不要通过补装 tomli 或降级 Alembic 绕过环境问题。

若机器可以直连 PyPI，仅对本次安装绕过失效代理及 pip 配置：

```powershell
python scripts/bootstrap.py --direct
```

这不会修改系统代理、用户环境变量或 `pip.ini`，也不会关闭 TLS 证书校验。公司网络必须使用代理时，应修正该终端或 pip 中的代理地址，并使用正常模式安装。

本机已有完整 uv 缓存时可以离线恢复：

```powershell
python scripts/bootstrap.py --offline --dev
```

离线缓存成功不代表原终端的代理已修好；没有缓存的机器需要先解决联网方式。

### 上传出现 EMBEDDING_CALL_FAILED / 502

这表示文件入库流程中的模型调用失败。页面现在会显示上游 HTTP 状态与固定分类提示，例如“上游 HTTP 404：接口或模型不存在”；API 的 `error` 对象另含 `upstream_status`（收到 HTTP 响应时）与 `failure_kind`。不会回显供应商原始响应、Key 或文档正文。

- **404**：先核对完整 endpoint；百炼文本 Embedding 使用 `/compatible-mode/v1/embeddings`。模型名称不存在也可能返回 404。
- **401 / 403**：检查 Key、业务空间、地域及模型权限。
- **400 / 422**：检查模型支持的维度、输入格式和接口协议。
- **429**：检查余额、配额及调用频率。
- **代理/连接失败或超时**：检查启动后端的终端代理、DNS、TLS 和服务可达性。

修改 `.env` 后需重启正在运行的 Uvicorn 进程。仅改 URL 不改变 Embedding 指纹，无需删除 Milvus 集合或重建数据库；失败文档可在页面再次点击“开始入库”，已清空队列时重新选择原文件上传。

### 启动出现 Embedding profile 与 collection 不一致

这表示现有 Milvus 集合的模型指纹与当前配置不同。模型名、Provider、向量维度及 `EMBEDDING_REVISION` 都参与指纹；**维度相同也不能混用不同模型的向量**。模型 URL、Key 和回答模型不参与此指纹。

如果只是误改 Embedding 配置，恢复创建该集合时的模型参数。例如本项目最初使用：

```dotenv
EMBEDDING_PROVIDER=qwen_online
QWEN_EMBEDDING_MODEL=text-embedding-v4
QWEN_EMBEDDING_DIMENSIONS=1024
EMBEDDING_REVISION=v1
MILVUS_COLLECTION=kb_chunks_qwen_v4_1024_v1
```

保存 `.env` 后重启后端。如果当前 PowerShell 设置过同名环境变量，它们优先于 `.env`；需同步修正或移除该终端的旧值。不要通过编辑 Milvus 集合描述、关闭指纹校验或直接删除集合来绕过检查。

如确实需要换模型，先确认新接口兼容当前 Provider 的请求格式，再设置新的 `MILVUS_COLLECTION`，创建新知识库并重新上传原文件进行向量化。已有知识库的版本仍引用旧模型与集合，单改集合名称不能完成迁移。当前在线 Provider 实现的是文本 `/embeddings` 协议，换成视觉/多模态模型名不能代替接口适配。

## 使用单页面前端

重启后端后打开 `http://127.0.0.1:8000/`，也可直接双击 [frontend/index.html](frontend/index.html)。HTML、CSS、JavaScript 均在这一个文件中，不依赖 CDN、Node.js 或打包工具。直接打开文件时，默认后端是 `http://127.0.0.1:8000/api/v1`；从后端首页打开时默认使用同源接口。

1. 点击右上角“连接设置”，填写后端地址。选择“新建知识库”，或填写已有知识库的 ID；ID 来自 `POST /api/v1/knowledge-bases` 的返回值，不是 Milvus collection 名称。
2. 多选或拖入 TXT、MD、PDF、DOCX，点击“开始入库”。页面逐文件上传，分别显示成功、复用或失败。失败项可重试，同页重试保留原幂等键。超时不代表服务器已取消入库，先刷新文档列表确认结果。
3. 输入问题，Enter 发送，Shift + Enter 换行。页面依次调用 `/retrievals` 和 `/answers`，显示真实的检索与生成阶段。点击回答中的引用编号或来源卡片可展开原文摘录，也可下载原文件。

**修改接口地址**：在“连接设置”中填写 `http://主机:端口` 或完整的 `http://主机:端口/api/v1`，连接成功后保存到此浏览器。也可修改 HTML 脚本顶部的 `DEFAULT_API_BASE` 作为初始默认值；已保存的浏览器设置优先。页面不需要模型 Key，也不会保存上传文件或聊天内容到浏览器存储。

页面默认限制单文件 20 MB；后端 `MAX_UPLOAD_MB` 调整后，可同步修改 HTML 中 `OPTIONS.maxFileBytes` 及页面提示。问答每次独立检索，不会将历史对话发送给模型。PDF 扫描件的 OCR 暂不支持。引用摘录来自后端 `citations[].excerpt`，当前最多 600 字，完整资料使用“下载原文件”查看。

跨域配置在后端 `.env` 中通过 JSON 数组设置，修改后重启后端：

```dotenv
CORS_ALLOW_ORIGINS=["null","http://127.0.0.1:5500","http://localhost:5500"]
```

以上是默认值，`null` 用于直接打开本地 HTML。若前端由其他域名或端口托管，将该页面的 origin 加入列表；仅使用后端首页时可设为 `[]`。`null` 也包含其他不透明来源，因此内部部署建议通过后端首页访问并移除它。当前是本机单用户应用，CORS 不代替登录认证。

可选静态服务方式（只暴露前端文件夹）：

```powershell
.\.venv\Scripts\python.exe -m http.server 5500 --bind 127.0.0.1 --directory frontend
```

打开 `http://127.0.0.1:5500` 后，在“连接设置”中将后端地址改为 `http://127.0.0.1:8000`。遇到“服务连接失败”或“加载失败”，检查后端是否启动、接口地址是否正确，以及页面 origin 是否在 CORS 列表中。

## 接口使用顺序

1. `POST /api/v1/knowledge-bases` 创建知识库，保存返回的字符串 `id`。
2. `POST /api/v1/knowledge-bases/{kb_id}/documents` 上传 multipart `file`；推荐每次上传提供 `Idempotency-Key`，网络重试沿用同一个键。
3. 成功上传返回 `201` 和 `status=ready`；相同文档复用返回 `200`、`reused=true`。接口在整个入库流程结束后返回。
4. 调用 `/retrievals` 获取片段、`/answers` 根据片段生成，或直接调用 `/questions` 完成问答。

请求示例：

`POST /api/v1/knowledge-bases/1/retrievals`

```json
{
  "question": "报销需要哪些材料？",
  "top_n": 5,
  "mode": "hybrid"
}
```

独立生成使用检索返回的 `chunk_key`，不接受客户端任意正文作为知识库资料：

`POST /api/v1/knowledge-bases/1/answers`

```json
{
  "question": "报销需要哪些材料？",
  "chunk_keys": ["这里替换为检索返回的64位片段键"]
}
```

后端重新校验片段归属、发布版本和原文。完整问答请求只需要问题：

`POST /api/v1/knowledge-bases/1/questions`

```json
{
  "question": "报销需要哪些材料？",
  "top_n": 5
}
```

省略 `top_n` 时使用 `CONTEXT_TOP_K`，默认 8；最大 20。检索默认 `hybrid`，独立检索可设为 `dense` 进行对照评测。所有数据库 ID 在 JSON 中序列化为字符串。

## API

| 方法 | 路径（前缀 `/api/v1`） | 用途 |
|---|---|---|
| POST | `/knowledge-bases` | 创建知识库 |
| POST / GET | `/knowledge-bases/{kb_id}/documents` | 同步上传 / 文档列表及幂等查询 |
| GET / DELETE | `/knowledge-bases/{kb_id}/documents/{id}` | 详情 / 删除 |
| GET | `/knowledge-bases/{kb_id}/documents/{id}/source` | 经归属校验下载原文件 |
| POST | `/knowledge-bases/{kb_id}/retrievals` | Top N 上下文 |
| POST | `/knowledge-bases/{kb_id}/answers` | 根据片段标识生成答案 |
| POST | `/knowledge-bases/{kb_id}/questions` | 检索与生成 |
| GET | `/health/live`、`/health/ready` | 健康检查 |

统一异常响应包含 `request_id`、`error.code/message/retryable`，上传失败还可包含文档 ID 和阶段。文档为空/解析失败为 422、不支持类型为 415、超限为 413、幂等或处理状态冲突为 409、依赖不可用为 503、上游超时为 504。

## 实现约束

- **切片**：设置支持 tokens/characters 两种单位。示例环境显式选择字符模式；Token 模式必须提供 `TOKENIZER_PATH`，不能用字符数量假装 token 数。结构切片保留页码、标题和偏移。
- **PDF**：支持文本层，扫描页面明确返回 `OCR_REQUIRED`；OCR 有回调扩展点，基础安装没有 OCR 运行时。复杂表格和双栏文本仍需抽样检查解析质量。
- **去重**：同一知识库的相同文件与处理配置直接复用；同一版本内相同 Embedding 输入只保存一份向量，全部出现位置保存在 occurrence 表。跨文档的同文片段保留独立来源和删除生命周期。
- **发布**：MySQL 是发布状态的权威来源，两路 Milvus 检索都过滤已授权、已发布版本。插入结果未知不盲目重放；MySQL 提交结果未知先核对，无法确认时保留数据。
- **删除**：正在入库的文档返回 409，避免与在途写入竞争；已完成文档先撤销检索资格，再清理向量、元数据和文件。清理失败可重复调用 DELETE。
- **模型切换**：模型、维度、编码规范、切片或分析器变化时重新入库。首版可使用新 collection 与新知识库上传语料，旧库按原配置清理；未提供自动原地迁移工具。维度相同不代表模型兼容，在线失败不会自动切到本地模型。
- **回答**：无证据时返回明确说明；模型输出必须通过结构和引用编号检查。引用存在不等于事实结论已被证明，Prompt 无法保证零幻觉，需用业务问题集验收。
- **上下文预算**：目前采用 UTF-8 字节数作为保守上界，`CONTEXT_MAX_TOKENS` 是预算参数，不宣称精确计算聊天模型 token；只发送完整片段。预算不足时应调整切片/预算。
- **本地身份**：首版是固定 `LOCAL_OWNER_ID` 的本机单用户服务，没有登录系统。需要多用户访问时，应先实现身份认证与知识库授权。

PyMilvus 2.6.18 的 AutoID 写入关闭 SDK 和 gRPC 自动重试。单次 RPC 有超时，调用前后检查上传总时限；首次写入还可能先读取 collection schema。线程等待超时不能强行终止解析器，因此这里提供协作式总时限，不承诺硬实时终止。

## 失败恢复

不启动后台队列或周期任务。服务中断后的过期 `processing` 版本和 `cleanup_pending` 版本可以手动恢复。先预览，再决定是否执行：

```powershell
.\.venv\Scripts\python.exe -m app.manage reconcile --older-than 600
.\.venv\Scripts\python.exe -m app.manage reconcile --older-than 600 --apply
```

工具只处理当前配置 collection 的未发布版本，核对发布状态后再清理。版本已发布或发布结果无法确认时跳过；清理未完成会保留待恢复状态。时间阈值必须大于上传总时限和 RPC 余量。

## 测试

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check app tests migrations
```

默认测试使用 HTTP mock、隔离 SQLite 和外部服务替身，覆盖四种解析、切片、模型响应验证、Milvus SDK 契约、迁移、完整 API 与失败恢复。它们不证明真实 MySQL/Milvus 部署或实际 RAG 回答质量。

真实服务测试均默认跳过，不读取应用 `.env`，必须显式设置环境变量：

| 测试 | 启用条件 | 行为 |
|---|---|---|
| Milvus | `RUN_MILVUS_INTEGRATION=1`、`TEST_MILVUS_URI`，可选 `TEST_MILVUS_TOKEN/DB_NAME` | 创建并清理随机测试 collection，验证原生 BM25、AutoID、RRF 与过滤 |
| MySQL | `RUN_MYSQL_INTEGRATION=1`、`TEST_MYSQL_HOST/PORT/USER/PASSWORD` | 使用有 CREATE/DROP DATABASE 权限的测试账号，创建并清理随机测试库，验证迁移与事务 |
| 千问 | `RUN_QWEN_CONTRACT=1`、`TEST_QWEN_EMBEDDING_URL/API_KEY`、`TEST_QWEN_CHAT_URL/API_KEY` | 发送固定短测试文本，产生少量在线模型费用；模型/维度有对应可选 TEST 配置 |

运行对应目录：`pytest tests/integration -q` 或 `pytest tests/contract -q`。不要把真实服务测试账号配置成没有隔离权限边界的生产账号。

## 项目结构与文档

- `app/controllers/`：HTTP Controller；`app/schemas/`、`app/views/`：请求及 JSON View。
- `app/models/`：领域对象与 SQLAlchemy Model；`app/repositories/`：事务和发布状态。
- `app/services/`：上传、去重、上下文、检索、生成、问答及恢复。
- `app/infrastructure/`：解析、切片、Embedding、聊天和 Milvus 适配。
- `migrations/`：显式 Alembic schema 迁移；`tests/`：自动化验证。
- [方案设计](docs/local-rag-design.md)、[开发规格](docs/backend-development-guide.md)、[实现与验收记录](docs/implementation-status.md)。
