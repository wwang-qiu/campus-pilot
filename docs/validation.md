> 最新检索评测更新：新增 48 条冻结留出问题与 8 条无答案问题；报告见 [检索优化评测](retrieval-optimization.md)。本轮后端回归为 **167 passed**（1 条第三方依赖警告），Ruff 通过。候选配置未通过留出门禁，保留原默认排序。以下部分旧记录为历史验证快照，不代表当前提交的验证结果。

> 后续模型实测更新：已完成真实 BGE 与 Cross-Encoder 检索对比，以及 DeepSeek 生成评测。最新结果见 [实测记录](../eval/MEASURED.md)。下文无模型结果保留为首次验证快照。

# 上传前验证记录

验证日期：2026-12-13（Asia/Shanghai）。针对当时工作区版本执行；后续提交包含额外改动，以下结果需在当前版本重新运行后才能作为当前版本验证结论。

## 实际结果

| 检查 | 命令或方法 | 结果 |
| --- | --- | --- |
| 后端测试 | `python -m pytest -q` | 167 passed，1 条第三方依赖警告（2026-12-13 复跑） |
| 前端依赖 | `npm ci` | 干净安装成功，145 个包 |
| 前端测试 | `npm test` | 2 个测试文件、3 个测试通过 |
| 前端构建 | `npm run build` | TypeScript 检查与 Vite 生产构建通过 |
| Python lint | `ruff check app tests scripts eval alembic` | 通过 |
| CI 配置 | `.github/workflows/ci.yml` | 已补回；本地按同一命令验证 ruff、mypy、167 tests、覆盖率 75.9% |
| 隔离启动 | `python -m scripts.verify_clean_start` | 通过，见下文 |
| 离线评测 | `python -m eval.runner --task all`，禁用外部 API 和模型 | 完成，原始结果已保存 |

环境：Windows、Python 3.12.16、Node.js 24.16.0、npm 11.13.0。后端使用本次新建的 `.venv-verify`，依赖安装成功；[精确包版本](../eval/verified-environment.json)已记录。没有复用已有 Python 依赖环境。

Windows Python 3.14 的安装尝试在 `asyncpg 0.30` 编译阶段失败，随后使用隔离的 Python 3.12 环境完成验证。建议克隆后使用 Python 3.12。安装时官方 PyPI 下载超时，后续使用清华镜像。

## 干净启动范围

验证脚本将当前源码、知识库、示例配置和新构建的前端复制到临时目录，不复制本地 `.env`、现有数据库或缓存；使用新 SQLite 数据库。它运行实际 Uvicorn 服务，通过 HTTP 检查：

- `/api/v1/health`、`/api/v1/ready`、`/api/v1/capabilities` 均为 200。
- `/docs` 和前端首页 `/` 为 200。
- 问候请求返回非空回答；选课政策请求返回非空回答和 1 条引用。
- 检查结束后停止服务并清理临时目录。

本次是当前源码的隔离副本验证，没有克隆尚未推送的远端版本；依赖使用上述新虚拟环境。模型与外部 API 显式禁用，验证的是离线演示路径。没有进行浏览器交互自动化，也没有验证真实教务业务系统。

机器没有 Docker 命令，未运行镜像构建或 Compose 启动。三档 Docker 配置的存在不等于三档部署均已验证。

检查结果摘要：[verified-clean-start.json](../eval/verified-clean-start.json)。复现需先安装项目依赖，并在 `frontend` 目录执行 `npm ci`、`npm run build`，再回到根目录运行验证脚本。

## 本次实测数字

原始报告：[verified-offline.json](../eval/verified-offline.json)。数据集：100 条意图样本、65 条检索问题、36 篇校园演示文档。

| 项目 | 本次结果 | 解释 |
| --- | --- | --- |
| 关键词意图基线 | 38% | 仅 `rule_based_intent`，不是 LLM |
| 覆盖层单独评估 | 66%，21 条未覆盖 | 未覆盖算未命中，不是生产组合准确率 |
| BM25 | P@1 30.77%，R@3 61.54%，MRR 0.5223 | 文档级指标 |
| hash 向量 | P@1 16.92%，R@3 14.87% | 确定性降级向量，没有语义模型 |
| BM25 + hash + RRF | P@1 24.62%，R@3 51.03% | 此配置没有超过 BM25 |
| 混合检索 + 词面精排 | P@1 30.77%，R@3 67.18% | 不是 Cross-Encoder |

未调用付费 LLM，没有加载 BGE 或 Cross-Encoder。因此没有验证 DeepSeek 准确率、语义检索增益、生成忠实度、幻觉率、线上延迟或吞吐。旧材料相关数字已标为历史未复现，首页和简历段落不再使用。

简历可以陈述已经实现的校园功能、36 篇演示政策、100/65 条离线集，以及测试和离线验证结果；不能写成真实校园上线效果。
