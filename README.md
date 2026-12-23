# CampusPilot

CampusPilot 是一个面向校园政策咨询与学生事务演示的问答系统。它把问题分流到直接回答、政策检索、多条款核对、事务工具或拒答路径，并在检索回答中返回来源引用。

> 项目使用模拟校园政策和事务数据，没有连接真实教务、后勤或支付系统。当前实现与验证边界见[限制说明](docs/12-limitations.md)和[验证记录](docs/validation.md)。

![CampusPilot 校园服务工作台与检索流程](docs/assets/hero-light.svg)

## 典型请求

- “选课预选阶段是什么时候？”走单轮检索，回答附带政策来源。
- “超过退课时间但因病需要办理怎么办？”需要改写问题并核对多个条款。
- “撤销我的证明申请”先读取模拟申请状态并检查权限；需要确认的写操作不会由模型直接执行。
- 越权、注入或缺少证据的问题进入拒答或人工处理路径。

## 请求如何处理

```mermaid
flowchart LR
    Q[校园问题] --> G[护栏与意图识别]
    G --> D[直接回答]
    G --> R[知识检索]
    G --> T[校园模拟工具]
    G --> X[拒答]
    R --> H[BM25 与向量召回]
    H --> F[RRF 与精排]
    F --> A[回答与来源引用]
    T --> A
    D --> A
    X --> A
```

API 使用 FastAPI，工作流由 LangGraph 编排。检索包含中文 BM25、可选稠密向量、RRF、Cross-Encoder 精排和多轮补检；事务演示通过受权限约束的工具完成。详细模块图见[架构与运行流程](docs/17-architecture-flow.md)。

## 快速运行

### Docker 演示

默认配置使用 SQLite、BM25 和进程内服务，不需要外部模型密钥：

```bash
docker compose up --build -d
```

打开 <http://127.0.0.1:8000>。API 文档在 <http://127.0.0.1:8000/docs>，健康检查在 <http://127.0.0.1:8000/api/v1/health>。

### 本地开发

建议使用 Python 3.12。先准备后端：

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
cp .env.example .env
uvicorn app.asgi:app --reload --port 8002
```

Windows PowerShell 可用 `Copy-Item .env.example .env` 代替 `cp`。不配置 `DEEPSEEK_API_KEY` 时进入离线演示模式。需要本地精排依赖时安装 `pip install -e ".[rerank]"`；模型首次加载可能下载权重。

另开终端启动 Web 工作台：

```bash
cd frontend
npm ci
npm run dev
```

访问 <http://127.0.0.1:5173>。前端开发服务器将 `/api` 请求代理到本地 API。更多环境选项见[配置参考](docs/07-configuration.md)。

## 检索评测

48 条冻结自建留出问题上，原有 RRF + Cross-Encoder 管线相较 BM25 基线的 P@1 为 **93.8%（45/48）**，R@3 为 **97.9%**。在开发集选择的新排序候选未通过留出发布门禁，默认排序因此保留原方案。

这组结果是同一份模拟校园政策语料上的文档级离线比较，不代表真实校园流量或跨语料效果。Self-RAG 生成评测使用不同样本和口径，自动裁判也没有独立专家复核。完整对照、数据划分和限制见[检索优化报告](docs/retrieval-optimization.md)；历史测量见[评测记录](eval/MEASURED.md)。

本地检查入口：

```bash
python -m pytest -q
python -m eval.runner --task intent
python -m eval.runner --task retrieval
```

前端检查在 `frontend/` 目录执行 `npm test` 和 `npm run build`。每次验证应以当前命令输出为准，历史结果见[验证记录](docs/validation.md)。

## 代码导航

| 目录 | 内容 |
|---|---|
| `app/agents/` | LangGraph 状态与节点 |
| `app/retrieval/` | 文档处理、召回、融合、精排与补检 |
| `app/tools/`、`app/skills/` | 校园事务模拟工具与受控技能 |
| `app/api/`、`app/services/` | HTTP 接口与对话编排 |
| `frontend/src/` | Web 对话工作台 |
| `knowledge/` | 校园政策演示语料 |
| `eval/`、`tests/` | 离线评测数据、指标与自动化测试 |
| `docs/` | 安装、架构、API、安全、部署和限制说明 |

可从[快速开始](docs/02-getting-started.md)、[API 参考](docs/06-api-reference.md)、[安全说明](docs/09-security.md)或[完整文档索引](docs/README.md)继续阅读。

## 当前边界

- 工具和政策均为模拟数据，不应用于真实学生事务办理。
- API 当前接收请求中的 `user_id`，尚未完成生产级身份认证与会话隔离。
- 上下文压缩策略已实现，但压缩后的历史尚未接入回答生成 Prompt。
- Docker 配置已提供；各部署组合是否在当前环境实际启动，以验证记录为准。

欢迎通过 Issue 或 Pull Request 提交问题与改进。贡献前请阅读 [CONTRIBUTING.md](CONTRIBUTING.md)。项目使用 [MIT License](LICENSE)。
