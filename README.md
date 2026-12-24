# Roma 智能助手 · 面向研发答疑的 Agentic RAG

当同一份 DSL 在不同端生成的代码表现不一致，开发者往往要翻框架规范、查历史工单，再判断旧方案是否适用于当前环境。**Roma 把文档、FAQ 和截图接入同一个问答界面，让开发者能从答案回到依据，也能看到系统为什么补查或停止。**

[快速开始](#快速开始) · [问答流程](#问答流程) · [分层架构](#分层架构) · [评测结果](#评测结果) · [可靠性实验](docs/reliability.md)

项目源于公司内部跨端框架的研发支持场景。公开版由个人重新实现，用文档模拟框架规范，用 [1,293 条公开 Agent 面试问答](data/faqs.json) 模拟历史工单沉淀的 FAQ。仓库不含企业私库或员工对话。截图诊断是公开版新增的功能。

## 一次问答里，哪些决定交给模型？

> 请仅根据知识库回答：Agent Workflow 如何保证节点原子性，并在部分成功后安全回滚？

这是题库里可以直接试的问题。打开右侧执行日志，可以沿着三个环节检查答案。

1. **确认检索范围。** “仅根据知识库”要求调用本地检索并禁用网页搜索。没有指定来源时，模型可以在允许的工具中选择，也可以直接回答。
2. **检查证据是否够用。** 看候选资料是否同时覆盖原子性和回滚。对于触发语义检查的复杂问题，系统会根据缺失点补查，或在条件不足时请求澄清。
3. **核对最终引用。** 将回答中的 `[资料N]` 与来源卡片对应。程序检查编号范围，离线引用评测再判断资料能否支持具体陈述。

这里采用 **Python 显式工具循环**。模型负责提出工具调用，执行器逐次检查权限、预算和停止条件。这样可以单独测试“一轮提出多个调用”“检索没有新资料”“引用编号越界”等失败路径。[查看回归测试](tests/test_reliability.py)

## 问答流程

```mermaid
flowchart TD
    A[用户输入] --> B{是否带图}
    B -->|文字| P[解析用户要求与工具权限]
    B -->|截图| V[视觉模型解析]
    V -->|控制台或布局| T[提取事实并结合原问题]
    T --> P
    V -->|设计稿对比| D[视觉模型直接回答]
    P -->|要求无法满足| S[说明限制或请求澄清]
    P -->|允许执行| L[执行指定工具或由模型选择]
    L -->|可直接回答| G[生成回答]
    L -->|调用工具| C{权限与预算检查}
    C -->|通过| K[查知识库 / 搜网页 / 重看历史截图]
    C -->|达到上限| G
    K --> E{评估已有资料}
    E -->|需要补查且有预算| L
    E -->|缺少用户条件| S
    E -->|生成或说明分歧| G
    G --> R[流式输出并检查引用编号]
    R --> U[浏览器展示与会话回放]
    S --> U
    D --> U
```

- **工具有两种上限。** 默认最多 3 轮、总计 6 次调用。模型一轮可以请求多个工具，因此每次执行前都要检查剩余次数。单次工具默认超时 20 秒，连续没有进展也会停止。
- **证据检查按需触发。** 对比较、原因、冲突等复杂问题，在获得新资料后检查证据。简单问题默认跳过。检查只看最近 8 条资料，每条最多 1,200 字，长文中的限定条件可能被截断。
- **截图按任务分流。** 控制台截图提取状态码、文件、行号和错误信息。布局截图区分可见现象与 CSS 推测。两者都把解析结果交给 Agent，是否检索取决于任务。设计稿对比直接输出视觉分析。

## 分层架构

| 层次 | 主要职责 | 代码入口 |
| --- | --- | --- |
| 交互与接口 | 浏览器展示 Markdown、来源卡片和执行日志。FastAPI 接收图文请求，通过 SSE 推送事件 | [Web](app/web/static/app.js) · [聊天接口](app/api/routes_chat.py) |
| Agent 编排 | 解析来源约束、补全追问、管理工具循环、评估证据与停止条件 | [策略](app/agent/policy.py) · [循环](app/agent/loop.py) · [状态](app/agent/state.py) · [证据](app/agent/evidence.py) |
| 工具与业务服务 | 执行检索、联网和历史截图查询，管理视觉解析与会话记忆 | [工具](app/agent/tools/) · [检索管线](app/services/retrieval/pipeline.py) · [视觉](app/services/vision.py) · [记忆](app/services/memory.py) |
| 模型与存储 | 调用 OpenAI 兼容接口，本地运行 BGE 向量模型，通过 Chroma 持久化索引 | [LLM](app/core/llm.py) · [向量化](app/core/embeddings.py) · [向量库](app/core/vectorstore.py) |

**数据如何进入检索。** 默认 Dense 模式在启动时同步两类索引。HTML、Markdown、TXT 文档按片段向量化。FAQ 只向量化问题，命中后返回完整问答和出处。两类数据分别维护清单，重启时跳过未变化的记录。[文档同步](app/services/indexer.py) · [FAQ 同步](app/services/faq_indexer.py)

**如何定位错误。** 如果回答缺少依据，先查 `/health/ready` 的索引数量和失败数，再看执行日志中是否调用了正确工具、是否命中目标 FAQ，最后对照 SSE 返回的来源和引用编号。流式输出后的编号检查只报告问题，无法撤回已经显示的文字。

## 评测结果

同一份 1,293 条 FAQ，使用 12 条由模型改写的 L4 问题，每题一个目标 FAQ，取前 4 条结果。首位命中衡量第一条是否正确，前四命中衡量目标资料是否有机会进入回答上下文。

| 检索策略 | 首位命中 | 前四命中 | MRR@4 | 平均检索耗时 |
| --- | ---: | ---: | ---: | ---: |
| BM25 关键词检索 | 7/12 | 7/12 | 0.583 | 17 ms |
| **Dense 向量检索（默认）** | 7/12 | 8/12 | 0.625 | 95 ms |
| Hybrid 合并候选后按向量相似度排序 | 7/12 | 8/12 | 0.625 | 1.92 s |
| RRF 按两路排名融合 | 8/12 | 9/12 | 0.694 | 1.82 s |
| Hybrid + Cross-Encoder 重排 | **10/12** | **10/12** | **0.833** | 34.22 s |

**为什么保留 Dense 默认配置？** 这组实验里，Hybrid 扩大候选池后沿用向量排序，前四命中数没有变化。RRF 多命中 1 题，重排多命中 2 题，但 CPU 重排平均耗时超过 34 秒。下一步值得验证只对难题重排，以及缩小候选池的效果。

> 每题会影响约 8.3 个百分点。实验使用独立的 FAQ 索引，重排输入限制为 128 tokens，CPU 同时执行建库任务。结果仅用于比较本次样本，不能推算企业工单解决率或线上延迟。[实测报告与输入指纹](docs/retrieval-results.md)

另外通过真实 `/api/chat` 接口抽测了 3 道 FAQ 原题。三次都检索并引用了目标 FAQ，模型裁判均判通过。问题明确要求查知识库，因此这组结果只验证指定检索流程。自主路由需要用 `--natural` 单独测试。

## 快速开始

建议使用 Python 3.12。前端由 FastAPI 直接提供，无需 Node 构建。以下命令在仓库根目录执行。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**先做本地自检。** 以下命令无需模型密钥，使用 FAQ 原题检查检索链路，不能衡量改写问题的泛化能力。

```bash
python -m unittest discover -s tests -v
python -m app.eval.run_retrieval_v2 --pipeline bm25 --smoke 50
```

**启动完整问答服务。** 首次配置时复制模板，已有 `.env` 会保留。

```bash
cp -n .env.example .env
```

在 `.env` 填写 `LLM_API_KEY`。默认使用阿里云百炼的 OpenAI 兼容接口。更换服务时一并设置 `LLM_BASE_URL` 和 `LLM_MODEL`。图片问答需要支持图像输入的 `VISION_MODEL`，默认复用主模型密钥。联网搜索需配置 `TAVILY_API_KEY`。

```bash
python -m uvicorn app.main:app --port 8000
```

访问 [聊天页面](http://127.0.0.1:8000/) 或 [API 文档](http://127.0.0.1:8000/docs)。首次启动会下载向量模型并建库，本次云环境在并行评测时约用 18 分钟。只想体验 FAQ 问答时，可改用以下命令，跳过向量模型下载和文档同步。

```bash
RETRIEVAL_MODE=bm25 python -m uvicorn app.main:app --port 8000
```

<details>
<summary>配置、接入自己的文档与接口调试</summary>

- 将 HTML、Markdown 或 TXT 文件放入 `data/` 的自建子目录，使用 Dense、Hybrid 或 RRF 模式重启。BM25 独立模式只查 FAQ。
- `RETRIEVAL_MODE` 可选 `dense`、`bm25`、`hybrid`、`rrf`。在线开启混合重排使用 `RETRIEVAL_MODE=hybrid` 和 `RERANK_ENABLED=true`。评测命令中的 `hybrid_rerank` 是实验名称。
- `AGENT_POLICY`、`QUERY_REWRITE`、`EVIDENCE_CHECK` 可分别控制工具策略、追问改写和证据检查。更多选项见 [配置模板](.env.example) 和 [配置定义](app/config.py)。
- `GET /health/live` 检查进程，`GET /health/ready` 检查启动同步结果。就绪检查不验证远端模型密钥。
- `GET /api/sessions/{session_id}/messages` 读取历史消息，`GET /api/sessions/{session_id}/trace` 回放执行日志。

服务启动后，另开终端查看 SSE 事件。

```bash
curl -N http://127.0.0.1:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"37f309f6-216b-4dc9-944e-b56d1478f57d","question":"请仅根据知识库回答：什么是 SDD？它和 Skills 有什么区别？","web_search_enabled":false}'
```

关闭网页搜索后，生成和视觉解析仍可能调用远端模型。使用真实内部资料前，请先确认模型服务、会话存储与截图缓存符合数据管理要求。

</details>

## 如何验证改动

| 要回答的问题 | 验证入口 |
| --- | --- |
| 改写后还能找到目标 FAQ 吗？ | [构造评测集](app/eval/build_retrieval_set.py) · [检索对照](app/eval/run_retrieval_v2.py) |
| 找到了资料，回答是否完整、引用是否有依据？ | [生成评测](app/eval/run_generation.py) · [引用评测](app/eval/run_citation.py) |
| 截图里的关键事实和错误字段是否提取正确？ | [视觉评测](app/eval/run_vision.py) |
| 用户没有指定工具时，Agent 能否自行检索并引用？ | [端到端评测](app/eval/run_e2e.py) |

启动服务后，用相同抽样种子对照指定检索和自主选择。以下命令会调用模型生成答案、执行裁判并写入会话历史，可能产生费用。

```bash
python -m app.eval.run_e2e --n 20 --seed 42 --out data/eval_runs/required.json
python -m app.eval.run_e2e --n 20 --seed 42 --natural --out data/eval_runs/natural.json
```

原始实验问题集为本地运行产物。重新比较检索策略时，请先生成并固定同一份改写集。参阅 [评测指南](app/eval/README.md) 和 [失败案例、指标边界与复测命令](docs/reliability.md)。
