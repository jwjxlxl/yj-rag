# 本地知识库 RAG：环境搭建、启动、测试与排错手册

适用于当前 FastAPI + MySQL + Milvus + 千问在线模型 + 单文件 HTML 前端。命令以 **PowerShell 运行应用、Linux 虚拟机运行数据库** 为主；每段均标明执行位置。本手册中的 Key、密码和业务空间 ID 都是占位符，不包含现有 `.env` 的秘密值。

部署顺序：**数据库服务 → Python 环境 → `.env` → MySQL 迁移 → FastAPI → 创建知识库 → 上传 → 问答**。

## 1. 准备环境与服务

| 组件 | 本项目使用方式 | 说明 |
|---|---|---|
| Python | 推荐 3.12，已验证 3.12.12 | `scripts/bootstrap.py` 明确选择 3.12；不要使用 Anaconda 3.8 创建项目环境 |
| Python 依赖 | `requirements.lock` | 固定运行依赖；PyMilvus 为 2.6.18，不随意单独升级 |
| Milvus | Standalone，Docker 优先 | 本手册使用已核对官方部署文件的 v3.0.7；当前环境已通过真实短文本入库、BM25/dense/RRF 检索及清理验证 |
| MySQL | 8.x，推荐新环境使用 8.4 LTS | 存放知识库、文档、版本和原文元数据；数据库与账号要提前准备 |
| Embedding | 千问 `text-embedding-v4`，1024 维 | 使用在线 OpenAI 兼容文本 Embedding 接口 |
| 回答模型 | 千问在线聊天模型 | 模板默认 `qwen-plus`；也可使用账号已开通且支持 JSON 输出的模型 |
| 前端 | `frontend/index.html` | HTML/CSS/JavaScript 在一个文件内，无需 Node.js、npm 或打包 |
| OCR | 暂不启用 | 扫描 PDF 不在当前支持范围 |

Milvus 的部署资源应满足所选版本的[官方前置要求](https://milvus.io/docs/prerequisite-docker.md)。个人开发虚拟机可先分配 4 核 CPU、8–16 GB 内存及足够的 SSD 空间，再依据数据量调整；这是开发起点，不是性能承诺。在线模型方案不要求本机 GPU。宿主机需要访问虚拟机的 19530、3306 端口，以及模型服务的 HTTPS 443 端口。

**已有 Milvus/MySQL 且可连接时，跳过新建部署步骤。** 不要在同一端口或已有数据目录上重复部署，也不要通过删除容器数据来排查应用错误。

### 1.1 安装 Docker 与 Compose

执行位置：**Linux 虚拟机**。先检查是否已安装：

```bash
docker version
docker compose version
```

若未安装，以下示例适用于受支持的 Ubuntu 系统，参考 [Docker 官方 Ubuntu 安装说明](https://docs.docker.com/engine/install/ubuntu/)；其他发行版使用[对应安装文档](https://docs.docker.com/engine/install/)，不要混用 Ubuntu 软件源。

```bash
sudo apt-get update
sudo apt-get install -y ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
. /etc/os-release
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${UBUNTU_CODENAME:-$VERSION_CODENAME} stable" | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo systemctl enable --now docker
sudo docker version
sudo docker compose version
```

下文统一使用 `sudo docker`。宿主机本地部署可使用 Docker Desktop 的 Linux 容器模式；当前已有 Linux 虚拟机时，直接在虚拟机运行更接近本项目已验证环境。

### 1.2 部署 Milvus Standalone

执行位置：**Linux 虚拟机**。以下用于全新部署目录：

```bash
mkdir -p ~/rag-services/milvus-3.0.7
cd ~/rag-services/milvus-3.0.7
curl -fL https://github.com/milvus-io/milvus/releases/download/v3.0.7/milvus-standalone-docker-compose.yaml -o compose.yaml
sudo docker compose -f compose.yaml config --quiet
sudo docker compose -f compose.yaml up -d
sudo docker compose -f compose.yaml ps -a
```

官方文件后缀为 **`.yaml`**。配置包含 Milvus、etcd、MinIO，以及一次性的卷权限初始化服务；初始化服务成功退出属于正常现象。不要只修改 Milvus 镜像版本而继续使用其他版本的配套配置。

检查运行状态：

```bash
sudo docker logs --tail 100 milvus-standalone
curl --max-time 5 -i http://127.0.0.1:9091/healthz
```

预期：Milvus 容器最终为 healthy，健康接口返回 `200 OK`。首次启动需要等待初始化完成。

| 端口/目录 | 用途 |
|---|---|
| 19530 | 后端 PyMilvus 和 Attu 的连接端口 |
| 9091 | 健康检查与管理指标，不是向量数据访问端口 |
| 9000 / 9001 | 官方 Compose 中 MinIO 的 API / 控制台端口 |
| 2379 | etcd 内部服务；后端和 Attu 不需要连接它 |
| `volumes/milvus`、`volumes/etcd`、`volumes/minio` | 默认位于 Compose 目录中的持久化数据；若设置 `DOCKER_VOLUME_DIRECTORY` 则以该目录为准 |

官方 Compose 用于起步部署，MinIO 示例凭据不是生产凭据。内部机器限制可访问来源；已有单容器部署与上述 Compose 的服务布局可能不同，以实际部署文件为准。

日常停止/恢复（在该 Compose 目录执行）：

```bash
sudo docker compose -f compose.yaml stop
sudo docker compose -f compose.yaml start
```

数据目录需保留。备份时同时考虑 MySQL 元数据、Milvus 配套持久化数据和应用 `storage/` 原文件，不能只保存一个 collection 名称。

执行位置：**宿主机 PowerShell**。将 IP 换为实际虚拟机地址；本环境使用过 `192.168.184.128`：

```powershell
Test-NetConnection 192.168.184.128 -Port 19530
curl.exe --max-time 5 -i http://192.168.184.128:9091/healthz
```

预期 `TcpTestSucceeded : True` 且健康检查 200。Attu 填 `192.168.184.128:19530`，应用 `.env` 填 `MILVUS_URI=http://192.168.184.128:19530`。

### 1.3 准备 MySQL 数据库

已有 MySQL 时，用管理员连接执行以下 SQL；替换密码及账号允许连接的来源：

```sql
CREATE DATABASE IF NOT EXISTS rag CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
CREATE USER 'rag'@'%' IDENTIFIED BY 'CHANGE_TO_A_STRONG_PASSWORD';
GRANT ALL PRIVILEGES ON rag.* TO 'rag'@'%';
```

若 `rag` 用户已存在，检查并复用账号，不必重复 `CREATE USER`。`%` 是便于开发接入的示例，稳定部署时限制为应用来源；授权仅限 `rag` 数据库。应用账号需要执行本项目迁移所需的 DDL 及日常 DML 权限。

没有 MySQL 时，可在 **Linux 虚拟机**用 Docker 新建：

```bash
mkdir -p ~/rag-services/mysql
cd ~/rag-services/mysql
umask 077
nano mysql.env
```

在 `mysql.env` 中填入以下内容，替换两个密码后保存：

```dotenv
MYSQL_ROOT_PASSWORD=CHANGE_TO_A_ROOT_PASSWORD
MYSQL_DATABASE=rag
MYSQL_USER=rag
MYSQL_PASSWORD=CHANGE_TO_AN_APP_PASSWORD
```

然后执行：

```bash
sudo docker volume create rag-mysql-data
sudo docker run -d --name rag-mysql --restart unless-stopped --env-file mysql.env -p 3306:3306 -v rag-mysql-data:/var/lib/mysql mysql:8.4
sudo docker logs --tail 60 rag-mysql
sudo docker exec -it rag-mysql mysql -urag -p rag
```

最后一条命令提示时输入应用密码，执行 `SELECT 1;` 验证。镜像初次初始化会创建应用库和账号；初始化环境变量只对空数据目录生效，后续改 `mysql.env` 不会自动修改已有用户密码。`mysql:8.4` 会随补丁更新，正式部署可固定已验证的镜像补丁或 digest。

宿主机检查 `Test-NetConnection 192.168.184.128 -Port 3306`。如果 MySQL 在宿主机本机，应用使用 `MYSQL_HOST=127.0.0.1`；如果在虚拟机，使用虚拟机 IP。

### 1.4 安装 Python 与项目依赖

执行位置：**宿主机 PowerShell**。安装 Python 3.12：可使用 [Python 官方下载](https://www.python.org/downloads/)，或在有 winget 的机器执行：

```powershell
winget install --exact --id Python.Python.3.12
```

安装后重新打开终端，验证并进入工程目录：

```powershell
py -3.12 --version
Set-Location E:\rag_demo
python scripts/bootstrap.py
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip --version
.\.venv\Scripts\python.exe -m pip check
```

若系统没有 `python` 命令，用 `py -3.12 scripts/bootstrap.py`。启动器本身可以由 Python 3.8 运行，但会查找**已安装的 3.12** 创建项目环境，不会自动下载解释器。不兼容的旧 `.venv` 先备份；已有 `.env` 不会被覆盖。

明确指定解释器的方式：

```powershell
python scripts/bootstrap.py --python "C:\path\to\Python312\python.exe"
```

也可在**全新、尚无 `.venv` 的目录**手动创建：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock
.\.venv\Scripts\python.exe -m pip check
if (-not (Test-Path -LiteralPath .env)) { Copy-Item -LiteralPath .env.example -Destination .env }
```

不要对已有环境反复运行未核对版本的 `python -m venv .venv`。无需激活环境，直接调用 `.venv` 中的 Python 可避免 PATH 和 PowerShell 激活策略干扰。

安装代理异常时，若机器可以直连 PyPI：

```powershell
python scripts/bootstrap.py --direct
```

该参数只影响安装子进程，不修改系统代理、`pip.ini`，也不关闭 TLS 校验。离线恢复仅适用于已安装 uv 且项目 `.cache/uv` 已有完整缓存的机器：`python scripts/bootstrap.py --offline --dev`。

Linux 运行后端的替代方式：先安装 Python 3.12 和对应 venv 支持，在项目根目录执行 `python3.12 scripts/bootstrap.py`，后续把 `.\.venv\Scripts\python.exe` 替换为 `.venv/bin/python`。不要把 宿主机的 `.venv` 复制到 Linux 使用。

## 2. 集中配置：项目根目录 `.env`

配置模板：[`.env.example`](../.env.example)；读取、默认值和校验逻辑：[config.py](../app/core/config.py)。相对文件路径以启动时工作目录为基准，因此在项目根目录执行命令。已填写 `.env` 的机器只修改需要调整的字段，不用模板覆盖整个文件。

常规启动时同名进程环境变量优先于 `.env`；显式构造 `Settings(...)` 可供测试覆盖。修改 `.env` 后需 **Ctrl+C 停止旧 Uvicorn，再重新启动**，配置不会自动热更新。Key 只保存在后端配置，不填写到 HTML 或上传接口中。

### 2.1 可参考的核心配置

以下为示例，服务地址、业务空间、密码和 Key 按实际填写；本机已有配置不应盲目替换：

```dotenv
LOCAL_OWNER_ID=1

MYSQL_HOST=192.168.184.128
MYSQL_PORT=3306
MYSQL_DATABASE=rag
MYSQL_USER=rag
MYSQL_PASSWORD='YOUR_MYSQL_PASSWORD'
MYSQL_CHARSET=utf8mb4

EMBEDDING_PROVIDER=qwen_online
QWEN_EMBEDDING_URL=https://YOUR_WORKSPACE_ID.cn-beijing.maas.aliyuncs.com/compatible-mode/v1/embeddings
QWEN_EMBEDDING_API_KEY='YOUR_EMBEDDING_API_KEY'
QWEN_EMBEDDING_MODEL=text-embedding-v4
QWEN_EMBEDDING_DIMENSIONS=1024
QWEN_EMBEDDING_BATCH_SIZE=10
QWEN_EMBEDDING_TIMEOUT_SECONDS=30
EMBEDDING_REVISION=v1
MODEL_MAX_RETRIES=2
MODEL_RETRY_BACKOFF_SECONDS=0.5

QWEN_CHAT_URL=https://YOUR_WORKSPACE_ID.cn-beijing.maas.aliyuncs.com/compatible-mode/v1/chat/completions
QWEN_CHAT_API_KEY='YOUR_CHAT_API_KEY'
QWEN_CHAT_MODEL=qwen-plus
QWEN_CHAT_TIMEOUT_SECONDS=60
QWEN_CHAT_TEMPERATURE=0.2
QWEN_CHAT_MAX_OUTPUT_TOKENS=1024

MILVUS_URI=http://192.168.184.128:19530
MILVUS_TOKEN=
MILVUS_DB_NAME=default
MILVUS_COLLECTION=kb_chunks_qwen_v4_1024_v1
MILVUS_TIMEOUT_SECONDS=15
MILVUS_CONSISTENCY_LEVEL=Strong

CHUNK_LENGTH_UNIT=characters
CHUNK_SIZE_CHARS=1800
CHUNK_OVERLAP_CHARS=270
UPLOAD_DIR=storage
MAX_UPLOAD_MB=20
MAX_REQUEST_BODY_MB=22
UPLOAD_TIMEOUT_SECONDS=180
REQUEST_TIMEOUT_SECONDS=120
CONTEXT_TOP_K=8
CONTEXT_MAX_TOKENS=6000
CORS_ALLOW_ORIGINS=["null","http://127.0.0.1:5500","http://localhost:5500"]
```

### 2.2 配置说明及约束

| 配置组 | 字段 | 用途与约束 |
|---|---|---|
| MySQL | `MYSQL_HOST/PORT/DATABASE/USER/PASSWORD` | 与 MySQL 实际库及账号一致；Alembic 不负责创建 MySQL 数据库本身 |
| Embedding 地址 | `QWEN_EMBEDDING_URL` | 完整 HTTP endpoint，结尾 `/embeddings`；百炼使用 `/compatible-mode/v1/embeddings` |
| Embedding 凭据 | `QWEN_EMBEDDING_API_KEY` | 对应地域、业务空间有模型调用权限的 Key |
| 模型与维度 | `QWEN_EMBEDDING_MODEL/DIMENSIONS` | 当前集合对应 `text-embedding-v4 / 1024`；改模型或维度需新集合并重新入库 |
| 向量化批量/超时 | `QWEN_EMBEDDING_BATCH_SIZE/TIMEOUT_SECONDS` | 默认每批 10 条、30 秒；当前批量配置最大 10，还需遵守模型输入长度限制 |
| 重试 | `MODEL_MAX_RETRIES/RETRY_BACKOFF_SECONDS` | 默认最多重试 2 次、退避基数 0.5 秒；认证/参数/404 不重试 |
| 回答模型 | `QWEN_CHAT_URL/API_KEY/MODEL` | 完整 `/chat/completions` endpoint；模型需支持当前消息和 JSON 输出格式 |
| 回答长度 | `QWEN_CHAT_MAX_OUTPUT_TOKENS` | 默认 1024；过小可能截断 JSON，触发输出格式错误 |
| Milvus | `MILVUS_URI/TOKEN/DB_NAME/COLLECTION` | URI 是 19530 服务地址；启用认证时填有效 token（如 `用户名:密码`），未启用时留空 |
| Milvus 写入 | `MILVUS_INSERT_BATCH_SIZE/TIMEOUT_SECONDS` | 默认 100 条/批、RPC 15 秒；AutoID 写入不盲目重放 |
| 字符切片 | `CHUNK_LENGTH_UNIT=characters`、`CHUNK_SIZE_CHARS/OVERLAP_CHARS` | 示例 1800/270；重叠必须小于块大小，无需 tokenizer 文件 |
| Token 切片 | `CHUNK_LENGTH_UNIT=tokens`、`TOKENIZER_PATH`、`CHUNK_TARGET_TOKENS/OVERLAP_TOKENS` | 默认 600/90；必须提供存在且与计数策略匹配的本地 tokenizer 文件 |
| 文档限制 | `MAX_UPLOAD_MB/MAX_REQUEST_BODY_MB` | 默认 20/22；请求体上限必须大于单文件上限，留出 multipart 开销 |
| 解析限制 | `MAX_DOCUMENT_PAGES/MAX_CHUNKS_PER_UPLOAD` | 默认 PDF 100 页、每次最多 1000 片段；DOCX 还有解压体积和成员数量限制 |
| 检索 | `DENSE_TOP_K/BM25_TOP_K/FUSION_TOP_K/RRF_K` | 默认 50/50/20/60，两路召回使用相同授权版本过滤并通过 RRF 融合 |
| 回答上下文 | `CONTEXT_TOP_K/MAX_CONTEXT_CHUNKS` | 默认 8/20；API `top_n` 为 1–20 的整数 |
| 上下文预算 | `CONTEXT_MAX_TOKENS` | 当前实现用 UTF-8 字节数作保守预算，不是精确聊天模型 token 计数 |
| 总时限 | `UPLOAD_TIMEOUT_SECONDS/REQUEST_TIMEOUT_SECONDS` | 默认上传 180 秒；`/questions` 检索与生成共用 120 秒总时限，拆分接口各有独立总时限；总时限与单次 HTTP 超时不同 |
| 前端跨域 | `CORS_ALLOW_ORIGINS` | JSON 数组；后端同源首页可设 `[]`；`null` 支持直接打开本地 HTML |

代码默认切片单位是 `tokens`，而模板特意设置为 `characters`；首次启动建议保留模板值。前端单文件 20 MB、上传等待 240 秒、单阶段问答等待 150 秒写在 HTML 的 `OPTIONS` 中，修改后端限制后需要同步调整页面。

百炼的原生 `/api/v1` 与 OpenAI 兼容 `/compatible-mode/v1` 是不同协议，不能仅凭后缀推导接口。参考[官方文本向量接口](https://help.aliyun.com/zh/model-studio/text-embedding-synchronous-api)及[聊天兼容接口](https://help.aliyun.com/zh/model-studio/compatibility-of-openai-with-dashscope)。模板模型名是起点，以账号已开通模型为准；不要把视觉 Embedding 模型名直接替换进文本接口。

## 3. 初始化并启动 FastAPI

执行位置：**PowerShell，项目根目录**。

```powershell
Set-Location E:\rag_demo
.\.venv\Scripts\python.exe -c "from app.core.config import Settings; Settings().validate_runtime(); print('Configuration OK')"
.\.venv\Scripts\python.exe -m alembic upgrade head
.\.venv\Scripts\python.exe -m alembic current
.\.venv\Scripts\python.exe -m uvicorn app.main:create_app --factory --host 127.0.0.1 --port 8000
```

依次确认无错误再执行下一条。配置校验不联网；迁移创建/更新 **MySQL 表**；Uvicorn 启动过程中创建或校验 **Milvus 数据库、集合、AutoID、BM25 函数和索引**，并加载集合。Milvus 集合不需要手工创建，结构不兼容时应用拒绝启动，不删除重建。

看到 `Application startup complete` 且没有后续绑定端口错误后访问：

| 地址 | 用途 |
|---|---|
| [首页](http://127.0.0.1:8000/) | 单页面知识库 |
| [Swagger](http://127.0.0.1:8000/docs) | 交互测试 API |
| [存活检查](http://127.0.0.1:8000/api/v1/health/live) | 服务进程响应 |
| [就绪检查](http://127.0.0.1:8000/api/v1/health/ready) | MySQL 连通/表存在、Milvus 集合已加载 |

就绪成功**不代表模型可调用**；需完成下面的上传和问答测试。修改配置后手动重启；开发时可加 `--reload` 监控源码，但不要依赖它自动检测 `.env`。

Linux 启动命令：

```bash
.venv/bin/python -m alembic upgrade head
.venv/bin/python -m uvicorn app.main:create_app --factory --host 127.0.0.1 --port 8000
```

页面“连接设置”可填后端根地址或带 `/api/v1` 的地址。后端首页默认同源，直接双击 HTML 默认连本机 8000；前端独立托管时填实际后端地址并配置 CORS。无需 npm。

当前应用使用固定本地主体，没有登录和多用户授权。需要其他机器访问时，`--host 0.0.0.0` 会扩大监听范围，须同时安排可信网络范围及认证；本手册默认仅本机访问应用。

## 4. 测试上传与问答

### 4.1 页面与 Swagger 测试

1. 打开首页，在“连接设置”中新建一个测试知识库，或输入已有知识库 ID。
2. 拖入 TXT/MD/文本 PDF/DOCX，点击“开始入库”。页面多选是逐个上传，检查每个文件的入库结果。
3. 对已入库内容提问，确认先显示检索中、再显示生成中，答案引用可展开且能下载对应原文件。
4. 测试空文件、损坏 PDF 等失败场景，应得到明确提示；当前不支持扫描 PDF 的 OCR。

Swagger 顺序：`POST /knowledge-bases` → `POST /knowledge-bases/{kb_id}/documents`（选择 `file`）→ `POST /knowledge-bases/{kb_id}/questions`。以下路径均带 `/api/v1` 前缀。

### 4.2 PowerShell + curl.exe 完整示例

在**第二个 PowerShell 终端**中按顺序执行。例子会创建测试知识库和文档，并发生少量在线模型调用。保留返回的字符串 ID，不假定知识库 ID 一定是 1。使用 `curl.exe` 避免 PowerShell 旧版 `curl` 别名；JSON 经 UTF-8 无 BOM 文件发送，兼容 PowerShell 5.1 和 PowerShell 7。

准备测试文件并检查服务：

```powershell
Set-Location E:\rag_demo
$ragBase = 'http://127.0.0.1:8000/api/v1'
$ragTestDir = Join-Path (Get-Location) ('.cache\manual-smoke-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $ragTestDir | Out-Null
$ragUtf8 = [System.Text.UTF8Encoding]::new($false)
curl.exe -sS --max-time 10 -i "$ragBase/health/ready"
if ($LASTEXITCODE -ne 0) { throw '无法连接后端' }
```

预期 HTTP 200，JSON 中 `status=ready`、`mysql=true`、`milvus=true`。确认后再继续。

**创建知识库**：

```powershell
$ragKbRequest = Join-Path $ragTestDir 'kb.json'
$ragKbResponse = Join-Path $ragTestDir 'kb-response.json'
[System.IO.File]::WriteAllText($ragKbRequest, (@{name='接口验收知识库'} | ConvertTo-Json -Compress), $ragUtf8)
curl.exe -sS --max-time 30 -X POST "$ragBase/knowledge-bases" -H 'Content-Type: application/json' --data-binary "@$ragKbRequest" -o $ragKbResponse -w "HTTP %{http_code}\n"
if ($LASTEXITCODE -ne 0) { throw '创建请求失败' }
$ragKb = Get-Content -LiteralPath $ragKbResponse -Raw -Encoding UTF8 | ConvertFrom-Json
if (-not $ragKb.id) { throw "创建失败，请查看 $ragKbResponse" }
$ragKbId = [string]$ragKb.id
$ragKb
```

预期 HTTP 201，返回 `id`、`name`、`request_id`。所有业务 ID 在 JSON 中是字符串。

**上传 TXT 文件**：

```powershell
$ragSample = Join-Path $ragTestDir 'sample.txt'
[System.IO.File]::WriteAllText($ragSample, '报销需要提交发票和审批单。', $ragUtf8)
$ragUploadKey = 'manual-' + [guid]::NewGuid().ToString('N')
$ragUploadResponse = Join-Path $ragTestDir 'upload-response.json'
curl.exe -sS --max-time 240 -X POST "$ragBase/knowledge-bases/$ragKbId/documents" -H "Idempotency-Key: $ragUploadKey" -F "file=@$ragSample;type=text/plain" -o $ragUploadResponse -w "HTTP %{http_code}\n"
if ($LASTEXITCODE -ne 0) { throw '上传请求中断，请先查询状态再重试' }
$ragUpload = Get-Content -LiteralPath $ragUploadResponse -Raw -Encoding UTF8 | ConvertFrom-Json
$ragUpload | ConvertTo-Json -Depth 8
if ($ragUpload.status -ne 'ready') { throw "尚未成功入库，请查看 $ragUploadResponse" }
$ragDocId = [string]$ragUpload.document_id
```

新入库返回 **201 + `status=ready`**；同内容及处理配置复用可能返回 **200 + `reused=true`**。返回 HTTP 成功前已同步完成解析、向量化、Milvus 写入及元数据发布。

上传表单字段必须为 `file`；不要手工设置 `multipart/form-data` 请求头，boundary 由 curl 生成。单请求只有一个文件，多文件重复调用该接口且使用不同幂等键。同一请求重试时沿用 `$ragUploadKey`，不要重新执行生成键那一行。

查询状态：

```powershell
curl.exe -sS --max-time 15 "$ragBase/knowledge-bases/$ragKbId/documents?offset=0&limit=20"
curl.exe -sS --max-time 15 "$ragBase/knowledge-bases/$ragKbId/documents?idempotency_key=$ragUploadKey"
```

**一次请求完成问答**：

```powershell
$ragQuestion = '报销需要哪些材料？'
$ragQuestionRequest = Join-Path $ragTestDir 'question.json'
$ragAnswerResponse = Join-Path $ragTestDir 'answer-response.json'
[System.IO.File]::WriteAllText($ragQuestionRequest, (@{question=$ragQuestion;top_n=5} | ConvertTo-Json -Compress), $ragUtf8)
curl.exe -sS --max-time 150 -X POST "$ragBase/knowledge-bases/$ragKbId/questions" -H 'Content-Type: application/json' --data-binary "@$ragQuestionRequest" -o $ragAnswerResponse -w "HTTP %{http_code}\n"
if ($LASTEXITCODE -ne 0) { throw '问答请求失败' }
$ragAnswer = Get-Content -LiteralPath $ragAnswerResponse -Raw -Encoding UTF8 | ConvertFrom-Json
$ragAnswer | ConvertTo-Json -Depth 10
if (-not $ragAnswer.PSObject.Properties['answer']) { throw "问答失败，请查看 $ragAnswerResponse" }
```

预期 HTTP 200；检查 `answer`、`citations`、`insufficient_evidence`。对于上述样例，答案应基于“发票和审批单”，引用中应有 `sample.txt` 及原文摘录。实际模型措辞可能不同。

可选：下载刚刚上传的原文件，验证来源接口（这里使用本轮返回的文档 ID）：

```powershell
curl.exe -sS --max-time 30 "$ragBase/knowledge-bases/$ragKbId/documents/$ragDocId/source" -o (Join-Path $ragTestDir 'source.txt') -w "HTTP %{http_code}\n"
```

样例响应结构（内容仅示意，字段以实际返回为准）：

```json
{
  "answer": "需要提交发票和审批单。[1]",
  "citations": [{
    "citation_id": 1,
    "document_id": "1",
    "document_version_id": "1",
    "file_name": "sample.txt",
    "excerpt": "报销需要提交发票和审批单。",
    "page_start": 0,
    "page_end": 0
  }],
  "insufficient_evidence": false
}
```

TXT 页码为 0 是正常的；PDF 引用通常带页码。`excerpt` 最多 600 字，完整内容使用来源下载查看。证据不足会返回明确说明，不应把上游服务失败当作“没有资料”。

### 4.3 分开测试检索与生成

沿用上一节的变量。前端采用这两个接口顺序调用，以展示真实阶段：

```powershell
$ragRetrievalRequest = Join-Path $ragTestDir 'retrieval.json'
$ragRetrievalResponse = Join-Path $ragTestDir 'retrieval-response.json'
[System.IO.File]::WriteAllText($ragRetrievalRequest, (@{question=$ragQuestion;top_n=5;mode='hybrid'} | ConvertTo-Json -Compress), $ragUtf8)
curl.exe -sS --max-time 150 -X POST "$ragBase/knowledge-bases/$ragKbId/retrievals" -H 'Content-Type: application/json' --data-binary "@$ragRetrievalRequest" -o $ragRetrievalResponse -w "HTTP %{http_code}\n"
if ($LASTEXITCODE -ne 0) { throw '检索请求失败' }
$ragFound = Get-Content -LiteralPath $ragRetrievalResponse -Raw -Encoding UTF8 | ConvertFrom-Json
if ($ragFound.error) { throw "检索失败，请查看 $ragRetrievalResponse" }
$ragFound | ConvertTo-Json -Depth 10

$ragGenerationRequest = Join-Path $ragTestDir 'generation.json'
$ragGenerationResponse = Join-Path $ragTestDir 'generation-response.json'
$ragKeys = @($ragFound.items | ForEach-Object { [string]$_.chunk_key })
[System.IO.File]::WriteAllText($ragGenerationRequest, (@{question=$ragQuestion;chunk_keys=$ragKeys} | ConvertTo-Json -Depth 4 -Compress), $ragUtf8)
curl.exe -sS --max-time 150 -X POST "$ragBase/knowledge-bases/$ragKbId/answers" -H 'Content-Type: application/json' --data-binary "@$ragGenerationRequest" -o $ragGenerationResponse -w "HTTP %{http_code}\n"
if ($LASTEXITCODE -ne 0) { throw '生成请求失败' }
Get-Content -LiteralPath $ragGenerationResponse -Raw -Encoding UTF8 | ConvertFrom-Json | ConvertTo-Json -Depth 10
```

`/retrievals` 返回 `items[].chunk_key/text/file_name/score_type`。混合检索的 `score_type=rrf`，该分数不是概率，不能直接作为余弦阈值使用。`mode` 仅属于 `/retrievals`，不要传给 `/questions`。`/answers` 仅接收服务端返回的片段键，不能提交任意原文冒充检索结果。每个问题独立检索，当前不发送历史对话。

### 4.4 Linux/macOS curl 简版

在可访问应用的终端执行；从响应中读取实际知识库 ID 并替换示例值：

```bash
curl -sS -i http://127.0.0.1:8000/api/v1/health/ready
curl -sS -i -X POST http://127.0.0.1:8000/api/v1/knowledge-bases -H 'Content-Type: application/json' -d '{"name":"接口验收知识库"}'
```

准备 UTF-8 的 `sample.txt`，然后执行（`KB_ID` 必须改为上一步的 ID；第一次上传前设置新幂等键，重试保持不变）：

```bash
KB_ID='替换为返回的ID'
UPLOAD_KEY="manual-$(date +%s)-$$"
curl -sS -i --max-time 240 -X POST "http://127.0.0.1:8000/api/v1/knowledge-bases/${KB_ID}/documents" -H "Idempotency-Key: ${UPLOAD_KEY}" -F 'file=@sample.txt;type=text/plain'
curl -sS -i --max-time 150 -X POST "http://127.0.0.1:8000/api/v1/knowledge-bases/${KB_ID}/questions" -H 'Content-Type: application/json' -d '{"question":"报销需要哪些材料？","top_n":5}'
```

### 4.5 自动化测试

默认测试使用替身及隔离 SQLite，不调用真实模型、不连接用户数据库：

```powershell
python scripts/bootstrap.py --dev
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check app tests migrations scripts
```

真实服务测试默认跳过，需要独立 `TEST_*` 环境变量，不自动使用 `.env` 中的连接信息：

| 测试文件 | 开关及参数 | 行为 |
|---|---|---|
| `tests/integration/test_milvus_live.py` | `RUN_MILVUS_INTEGRATION=1`、`TEST_MILVUS_URI`；可选 `TEST_MILVUS_TOKEN/DB_NAME` | 创建并清理随机集合，验证 AutoID、BM25、RRF、过滤与删除 |
| `tests/integration/test_mysql_live.py` | `RUN_MYSQL_INTEGRATION=1`、`TEST_MYSQL_HOST/USER/PASSWORD`；可选 `TEST_MYSQL_PORT` | 测试账号需 CREATE/DROP DATABASE 权限，只创建并清理随机测试数据库 |
| `tests/contract/test_qwen_live.py` | `RUN_QWEN_CONTRACT=1`、`TEST_QWEN_EMBEDDING_URL/API_KEY`、`TEST_QWEN_CHAT_URL/API_KEY` | 发送固定短文本，会产生少量费用；可另设 `TEST_QWEN_EMBEDDING_MODEL/DIMENSIONS`、`TEST_QWEN_CHAT_MODEL` |

例如在配置好独立测试参数后执行 `.\.venv\Scripts\python.exe -m pytest tests/integration/test_milvus_live.py -q`。不要用生产账号替代有明确隔离范围的测试账号。

## 5. 常见报错排查清单

先记录请求返回的 `request_id`、`error.code/message`，再按故障层排查。`/docs` 能打开只证明 HTTP 服务存在；`/health/ready` 200 也不证明在线模型成功。

| 症状/错误 | 常见原因 | 处理方式 |
|---|---|---|
| `ProxyError`、安装末尾 `No matching distribution` | pip 未连上索引，或默认解释器过旧 | 检查 `.venv` Python/pip 版本；直连可用时运行 bootstrap `--direct`，代理必需时修正代理 |
| `tomli; python_version < "3.11"` | 使用了 Python 3.8 等旧解释器 | 用 Python 3.12 启动器恢复环境，不靠降级 Alembic 绕过 |
| `CONFIGURATION_ERROR` | Key 缺失、URL 不完整、tokenizer 缺失 | 对照 `.env.example`，运行配置校验；确认工作目录正确 |
| `MYSQL_UNAVAILABLE`、Access denied、Unknown database | 主机、密码、库或账号来源权限不符 | 检查 3306、数据库与账号；注意 Docker 初始环境变量不会改已有密码 |
| `DATABASE_SCHEMA_MISSING` | 未执行迁移 | 配置正确的 MySQL 后执行 `alembic upgrade head` |
| Milvus `Deadline exceeded` / `MILVUS_UNAVAILABLE` | VM 网络、端口映射、转发、防火墙、认证或 RPC 超时 | 按 5.1 分层检查，勿仅根据 ping 判断正常 |
| `COLLECTION_SCHEMA_MISMATCH` | 模型指纹、字段、维度、BM25 或索引不兼容 | 恢复原配置；确需换模型则新集合、新知识库重新入库，不能只改集合描述 |
| `EMBEDDING_CALL_FAILED`，上游 404 | 完整路径或模型名不正确 | 百炼使用 `/compatible-mode/v1/embeddings`；不是 `/api/v1/embeddings` |
| 上游 401 / 403 | Key、地域、业务空间或权限不匹配 | 检查后端 Key 与地址对应关系，不把 Key 发到前端 |
| 上游 400 / 422 | 请求协议、维度或输入长度不支持 | 核对模型限制，缩短切片或降低批量；不要自动换模型 |
| 上游 429 / 5xx | 限流、配额或供应商故障 | 检查额度/状态，等待后重试；已有有限重试不能替代配额管理 |
| `UPSTREAM_TIMEOUT` / `UPLOAD_TIMEOUT` | 模型慢、网络问题或整批入库超时 | 按 5.2 区分单次超时与总时限，先查文档状态再重试 |
| `UNSUPPORTED_FILE_TYPE`（415） | 后缀不支持，或真实签名不匹配 | 支持 txt/md/pdf/docx；不能把 `.doc` 改名 `.docx` |
| `EMPTY_FILE` / `EMPTY_DOCUMENT`（422） | 空文件或无可提取正文 | 检查文件大小及正文，不能只包含图片/空白 |
| `DOCUMENT_PARSE_FAILED`（422） | PDF 加密/损坏、DOCX ZIP/文档结构异常 | 解密或用原软件重新导出，先用小样本验证 |
| `TEXT_DECODE_FAILED`（422） | TXT/MD 编码无法可靠解析 | 转换为 UTF-8 文本后重试 |
| `OCR_REQUIRED`（422） | PDF 页面没有有效文本层 | 上传带文本层的 PDF 或转换后的文本；OCR 暂未接入 |
| `FILE_TOO_LARGE`（413） | 文件、请求体、PDF 页数、DOCX 解压规模或片段数超限 | 按消息定位实际限制，拆分文档；调大文件限制需同步前端 |
| `DOCUMENT_PROCESSING` / `IDEMPOTENCY_CONFLICT`（409） | 入库未结束，或同键用于不同文件 | 查询状态；不同文件换键，同次重试沿用键 |
| `EMBEDDING_RESPONSE_INVALID`（502） | 响应数量、索引、维度或向量值不符合约定 | 核对模型与请求协议；不要截断/填补向量来绕过校验 |
| `LLM_OUTPUT_INVALID`（502） | JSON 格式、引用或输出长度不合法 | 确认模型支持 JSON 输出，检查输出 token 上限；重新检索后重试 |
| `CONTEXT_STALE`（409） | 生成前片段已删除或版本过期 | 重新检索取得有效 chunk_key，不复用旧片段键 |
| 页面连接失败但 curl 成功 | 后端地址或 CORS 不正确 | 优先用后端首页；独立前端添加准确 origin 并重启，CORS 列表不能用 `*` |
| 地址占用 / WinError 10048 | 8000 已被另一个进程使用 | 结束已知的旧服务，或改端口并同步页面地址，不盲目结束未知进程 |

### 5.1 Milvus 无法连接：按顺序检查

宿主机 PowerShell：

```powershell
Test-NetConnection 192.168.184.128 -Port 19530
Test-NetConnection 192.168.184.128 -Port 9091
curl.exe --max-time 5 -i http://192.168.184.128:9091/healthz
```

若宿主机超时，在 Linux 虚拟机执行只读检查：

```bash
sudo docker ps -a
sudo docker logs --tail 100 milvus-standalone
curl --max-time 5 -i http://127.0.0.1:9091/healthz
sudo ss -lntp '( sport = :19530 or sport = :9091 )'
sysctl net.ipv4.ip_forward
sudo iptables -S FORWARD
sudo iptables -S DOCKER-USER
sudo iptables -t nat -S DOCKER
```

虚拟机内正常、宿主机 TCP 超时，说明需继续查虚拟机网络、Docker 转发或防火墙。按发行版查看 `firewall-cmd --state / --list-all` 或 `ufw status verbose`，只放行所需来源及端口；不要直接关闭防火墙作为长期方案。iptables 命令不存在时按系统实际 nftables/Docker 配置检查。

本环境曾确认 **`net.ipv4.ip_forward=0`** 导致 Docker 桥接转发失败。确认属于该情况后开启并持久化：

```bash
sudo sysctl -w net.ipv4.ip_forward=1
echo 'net.ipv4.ip_forward = 1' | sudo tee /etc/sysctl.d/99-milvus-ip-forward.conf
sudo sysctl -p /etc/sysctl.d/99-milvus-ip-forward.conf
```

再从宿主机复测 TCP 和健康接口。19530 可达后，如仍报 RPC 错误，再检查 token、数据库名称、SDK/服务端版本及 Milvus 日志。ping 成功不等于 TCP 或 RPC 成功，9091 成功也不等于集合可以加载。

### 5.2 向量化超时与上传中断

先区分错误类别。上游 404/401 不会因加长超时而修复；`failure_kind=proxy_error/connection_error` 应先修复网络。确为服务响应慢时，再考虑减小文件和片段、降低 `QWEN_EMBEDDING_BATCH_SIZE`，或合理增加单次模型超时及总时限。

默认单次向量化 30 秒、聊天 60 秒；上传总时限 180 秒、问答处理时限 120 秒。重试和多批次会消耗总预算，上传总时限是协作式检查，不能硬性终止阻塞解析线程。客户端超时不代表服务器回滚，先用文档列表或幂等键查询结果，确认后再重试。

进程中断后若长期处于 `processing` / `cleanup_pending`，先预览恢复操作：

```powershell
.\.venv\Scripts\python.exe -m app.manage reconcile --older-than 600
```

核对预览目标后，需执行清理时再运行：

```powershell
.\.venv\Scripts\python.exe -m app.manage reconcile --older-than 600 --apply
```

恢复只处理当前 collection 的过期未发布版本；版本已发布或发布状态无法确认时跳过。调整上传时限后，恢复阈值也应大于总时限和 RPC 余量。

### 5.3 模型指纹不一致

当前集合对应 `qwen_online / text-embedding-v4 / 1024 / v1`。模型名、维度、revision、编码相关配置参与指纹；URL、Key、聊天模型不参与。换 URL 无需删集合；换 Embedding 模型即使仍为 1024 维，也不能直接使用旧向量。

误改时恢复创建集合时的配置。确需换模型时，确认接口协议后使用新 collection 和新知识库重新入库。当前没有自动迁移工具，也没有已实现的“按文档 ID 上传新版本”接口；同名文件内容变化会作为不同内容处理，不能假定旧文档自动退出检索。

## 6. 代码中的 container 与部署容器

`app/core/container.py` 的 `AppContainer` 是普通 Python 对象，集中持有配置、连接客户端、Repository 和业务服务；与 Docker 运行 Milvus/MySQL 的容器是不同层面的概念。

应用生命周期中，`build_container(settings)` 创建并装配依赖，保存到 `app.state.container`。请求进入 Controller 后，FastAPI 解析 `Depends(get_container)`，调用 `get_container(request)` 取得该对象，再注入 `container` 参数：

```text
应用启动 → build_container → AppContainer → app.state.container
HTTP 请求 → Depends(get_container) → 取出同一对象 → Controller 调用业务服务
应用关闭 → container.close() → 关闭模型/Milvus 客户端、释放数据库连接池
```

例如文档列表使用 `container.repository.list_documents(...)`，原文件下载使用 `container.documents.source(...)`。这样 Controller 不负责创建数据库连接或组装检索流程。默认每个应用实例在所属进程中创建一套依赖；不是每个请求重新连接所有服务。多 worker 会各有自己的容器，数据库 Session 则通过工厂按操作创建，不是全局共享同一个 Session。

测试可通过 `create_app(settings, container=测试容器)` 注入替身；外部注入资源由测试调用方负责关闭。这也是默认测试可以隔离真实模型、MySQL 和 Milvus 的原因。该实现是手工装配依赖，FastAPI 负责路由参数注入，并未引入自动扫描注册的第三方 IoC 框架。

## 7. 验收边界与参考

当前环境已做过真实千问短文本向量化、Milvus 临时集合入库、原生 BM25 + dense + RRF 检索与有效引用生成。该专项验证使用临时 SQLite 元数据，不等于目标 MySQL 的全部写入、并发和权限场景已经验收。默认自动化与线上链路验证各自的范围见[实现与验收记录](implementation-status.md)。

本手册中的部署命令用于复现新环境，编写文档时没有重新部署数据库或改写当前 `.env`。部署文件及模型路径参考：

- [Milvus Docker Compose 官方说明](https://milvus.io/docs/install_standalone-docker-compose.md)
- [Milvus v3.0.7 官方 Compose 文件](https://github.com/milvus-io/milvus/releases/download/v3.0.7/milvus-standalone-docker-compose.yaml)
- [Docker Engine 安装](https://docs.docker.com/engine/install/)
- [阿里云文本向量接口](https://help.aliyun.com/zh/model-studio/text-embedding-synchronous-api)
- [阿里云 OpenAI 兼容接口](https://help.aliyun.com/zh/model-studio/compatibility-of-openai-with-dashscope)
- [开发规格](backend-development-guide.md)与[方案设计](local-rag-design.md)
