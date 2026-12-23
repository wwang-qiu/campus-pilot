# CampusPilot

CampusPilot 是一个校园政策问答与学生事务演示项目。它结合意图路由、混合检索和受控工具调用，提供 FastAPI API、流式对话接口和 React Web 工作台。

> 项目使用模拟校园政策与事务数据，不连接真实教务、后勤或支付系统。

## 功能

- 五路请求处理：直接回答、单轮检索、多轮检索、事务工具和拒答。
- 混合检索：中文 BM25、可选稠密向量、RRF 融合和 Cross-Encoder 精排。
- 政策引用、证据核验和证据不足处理。
- 校园事务模拟工具，包含参数校验、权限检查、人工确认和幂等控制。
- FastAPI JSON/SSE 接口，以及 React + TypeScript Web 工作台。
- 离线评测、自动化测试、结构化日志和 Prometheus 指标。

## 技术栈

- 后端：Python、FastAPI、LangGraph、SQLAlchemy
- 检索：BM25、RRF、sentence-transformers（可选）
- 前端：React、TypeScript、Vite
- 存储与部署：SQLite 默认；可配置 PostgreSQL、Redis、Qdrant；Docker Compose

## 环境要求

- Python 3.12（项目要求 Python 3.11+；Windows 上建议使用 3.12）
- Node.js `^20.19.0` 或 `>=22.12.0`
- Docker Desktop（仅 Docker 部署需要）

## 快速开始

### Docker 演示

默认使用 SQLite、BM25 和内存服务，不要求外部模型 API 密钥：

```bash
docker compose up --build -d
```

- Web/API：<http://127.0.0.1:8000>
- API 文档：<http://127.0.0.1:8000/docs>
- 健康检查：<http://127.0.0.1:8000/api/v1/health>

查看日志并停止：

```bash
docker compose logs -f api
docker compose down
```

### 本地后端

```bash
git clone https://github.com/wwang-qiu/campus-pilot.git
cd campus-pilot
python -m venv .venv
```

激活虚拟环境并安装开发依赖：

```bash
# macOS / Linux
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env

# Windows PowerShell
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env
```

启动 API：

```bash
uvicorn app.asgi:app --reload --port 8002
```

没有配置 `DEEPSEEK_API_KEY` 时，应用使用离线演示回答。启用本地 Cross-Encoder 可安装：

```bash
pip install -e ".[rerank]"
```

首次启用本地模型时可能需要下载模型权重。

### 本地前端

在另一个终端执行：

```bash
cd frontend
npm ci
npm run dev
```

打开 <http://127.0.0.1:5173>。开发服务器会将 `/api` 请求代理到本地 API。

## API

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/api/v1/health` | 存活检查 |
| `GET` | `/api/v1/ready` | 就绪检查 |
| `GET` | `/api/v1/capabilities` | 查看实际运行后端与降级状态 |
| `POST` | `/api/v1/chat` | 非流式对话 |
| `POST` | `/api/v1/chat/stream` | SSE 流式对话 |

完整接口字段见 <http://127.0.0.1:8002/docs> 或 [API 参考](docs/06-api-reference.md)。

## 配置

环境变量模板：

- 后端：[.env.example](.env.example)
- 前端：[frontend/.env.example](frontend/.env.example)

`.env` 用于本地配置，已加入 Git 忽略规则。不要提交真实密钥。

## 测试与评测

后端测试和离线评测：

```bash
python -m pytest -q
python -m eval.runner --task intent
python -m eval.runner --task retrieval
```

前端测试和构建（在 `frontend/` 目录执行）：

```bash
npm test
npm run build
```

48 条冻结自建检索留出问题上，原有 RRF + Cross-Encoder 管线的 P@1 为 93.8%（45/48），R@3 为 97.9%；开发集选出的新排序候选未通过留出发布门禁。评测范围、数据集、逐题结果和限制见[检索优化报告](docs/retrieval-optimization.md)。历史测量见[评测记录](eval/MEASURED.md)。

## 项目结构

```text
app/          API、工作流、检索、工具与服务
frontend/     React + TypeScript Web 工作台
knowledge/    校园政策演示语料
eval/         评测程序、数据集与结果
scripts/      开发、导入和验证脚本
tests/        自动化测试
docs/         使用、架构、安全、部署与评测文档
```

## 文档

- [快速开始](docs/02-getting-started.md)
- [系统架构](docs/03-architecture.md)
- [意图路由与检索](docs/04-五层意图路由.md)
- [智能体与工具](docs/05-agents-and-tools.md)
- [配置参考](docs/07-configuration.md)
- [安全说明](docs/09-security.md)
- [部署说明](docs/11-deployment.md)
- [限制与路线图](docs/12-limitations.md)
- [完整文档索引](docs/README.md)

## 已知限制

- 事务工具和政策语料均为演示数据，不应用于真实业务办理。
- API 尚未完成生产级身份认证和会话隔离。
- 上下文压缩已实现，但压缩后的历史尚未接入回答生成 Prompt。
- 不同模型和降级后端的效果可能不同，评测结论仅适用于报告记录的样本与配置。

## 贡献

问题和改进建议欢迎通过 GitHub Issues 或 Pull Requests 提交。贡献前请阅读 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 许可证

本项目使用 [MIT License](LICENSE)。
