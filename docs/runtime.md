# 单实例 Agent 运行与恢复

## LangGraph 执行与升级

安装 requirements.txt 中的 LangGraph 1.3.6 和 langgraph-checkpoint 4.4.2。首次启动自动创建 graph_checkpoints 和 graph_writes 两张表。**升级前先完成旧版未结束的问答**。历史消息和 SSE 记录可以继续读取。当前执行配置版本为 `langgraph-v6-recovery`，早期手写循环及旧版执行图的未完成任务无法跨版本恢复，请求 resume 会返回 409，需重新提问。

- [StateGraph](../app/agent/loop.py) 为每个 run 分配独立线程。节点用 Runtime.context 获取模型、原图和会话工具，图状态保存解析后的文本、计划、证据和输出。原图仍保存在任务输入和会话归档。
- [执行图](../app/agent/flow.py) 将来源策略、指定检索、模型决策、证据判断和结束检查拆开。视觉节点可以单独直答。custom 流传递增量和业务事件，values 用于读取已完成节点的状态。接口汇总用量，透传图的业务事件。
- [并行工具](../app/agent/dispatch.py) 在分发前完成权限、去重与预算检查。Send 为每次只读调用创建独立任务，results 通过 reducer 汇集。依赖查询放到下一轮。超时和工具服务异常转成业务结果，不自动重复扣费重试。
- [SQLGraphSaver](../app/services/graph_store.py) 实现 BaseCheckpointSaver 的异步读写接口。LangGraph 决定何时保存和复用结果，SQLAlchemy 负责把检查点和任务写入保存在同一业务库，兼容 SQLite WAL 与 MySQL。只支持当前根图的执行与恢复，未实现历史分叉、子图命名空间或同步调用。图使用同步持久化策略，额外的数据库写入有延迟成本。
- 图写入与业务终态是不同事务。若图已完成但最终消息尚未提交，恢复时可读取终态并重新交付。任务预算单独保存，恢复时沿用已结算用量。完成、取消或不可恢复的输入错误会在提交终态时清理图数据。可恢复的失败任务保留检查点，删除会话时一起删除。

## 启动与降级

服务取得实例锁并完成 SQL 初始化后，后台开始同步知识库。索引准备期间可以查询健康状态、会话和已提交的事件。数据库或实例锁初始化失败仍会阻止启动。

| `/health/ready` 的 phase | HTTP 状态 | 行为 |
| --- | --- | --- |
| `building` | 503 | 问答和恢复接口返回 503 并附带 `Retry-After`，客户端稍后重试 |
| `ready` | 200 | 索引已通过数量及失败项检查 |
| `degraded` | 503 | 同步已结束，但存在失败项、缺失数据或稀疏索引不可用，仍可使用已就绪的能力 |
| `failed` | 503 | 同步发生异常，暂停访问本地检索库，历史查询和无需查库的问答仍可使用。检查服务日志、修复数据后重启 |

## 路由与输入

`WEB_SEARCH_ALLOWED=false` 会禁用搜索工具。`WEB_SEARCH_DEFAULT=false` 只指定默认选择，客户端仍可主动开启。两者都不控制模型服务本身的出站流量。纯文本问题先应用来源规则，命中 FAQ 标准化题面或近似题面后优先查本地库。近似匹配仅处理不超过 512 字的输入，要求至少 6 个不同的相邻字符对重合，Dice 系数至少 0.72。领域词加疑问意图也会触发查库。关闭 AGENT_POLICY 后不强制首查，工具禁令仍生效。

服务启动时检查索引同步结果、FAQ 数量和长文档片段数。仅在默认 BGE Dense、未启用重排、只有 FAQ 且索引就绪时启用题面筛选。查看 `/health/ready` 的 `route_min_overlap`，缺省或 0 表示未启用。修改阈值后重启，原有未完成任务会因配置变化拒绝恢复。

新会话中的可选预检索如果触发题面筛选，`policy` 事件会携带 `overlap` 和 `overlap_min`。当 `reason=skip_probe`，本轮移除 `kb_search`，不会进行本地向量编码。强制核验、已有上下文或历史图片时保留检索机会。来源禁令始终优先。允许联网时，网络工具仍按本轮授权提供。

每次最多 8 张图，每张 data URL 默认至多 5 MiB，最多 2500 万像素。接受 JPEG、PNG、GIF、WebP，多图对比至少两张图。无图且问题为空、场景或图片无效时在创建任务之前返回 422，超限返回 413。文字问题最多 32,768 字符。模型返回 length、content_filter 或既没有结束标志也没有用量时，终止本轮，已展示的增量文字可能不完整。

## 回答模式与事件

- `ANSWER_MODE=auto` 为默认配置。默认流式输出，结束时检查引用编号。提问形式不触发严格核验。一般知识预查没有相关候选时允许通用回答并收回工具。指定来源、内部问题或强制核验缺少必要证据时停止作答。
- 开启 `QUERY_REWRITE` 后，auto 和 strict 对已计划的本地首查按问号、分号或换行识别 2 至 3 个问句，复用历史前缀和筛选条件并行查库。每个子查询占一次工具预算，结果按计划顺序去重编号，生成时保留完整问题。预算不足、含网址或多个错误码时保持整句。历史、案例、截图分析和单次检索对照组不拆分。可查看 `policy.subqueries`。
- `ANSWER_MODE=fast` 保持整句检索，保留流式输出，结束时检查引用编号。证据检查仍受 `EVIDENCE_CHECK` 控制。已输出文字无法撤回。
- `ANSWER_MODE=strict` 或网页“核验”（请求字段 `force_verify=true`）要求可引用的编号资料。即使关闭普通证据检查也要先判断覆盖。禁止使用所需来源时不会绕过限制。OCR 提问沿用文字问答策略。多图对比带问题时，截图观察作为编号资料并强制核验。未填写问题时直接返回 OCR 原文或多图差异。
- `policy` 说明起始策略，`retrieval_quality` 记录每批候选的相关度、首位分数与分差，`evidence` 报告子问题覆盖和缺口。严格路径的 `verification` 带有尝试次数、结果和通过时的原文片段编号。以 `result_check.verification` 区分通过、跳过、未进入核验和失败。来源卡片和过程事件仍会先于正文发出。
- 严格模式只在检查通过后交付正文。草稿在图检查点中可能暂存，恢复时不向浏览器重放。核验超时、格式异常或预算耗尽时不放行草稿。检查、生成、修正和复核均占用同一任务的模型调用预算。见[判断规则和复测方法](reliability.md#执行策略与代价)。

## 并发约定

使用 Python 3.12 和一个 Uvicorn worker。一个数据库只能由一个运行中的 Roma 实例管理，切勿把线上库用作测试或评测实例。启动时会将遗留的 running 记录标记为 interrupted。启动前通过本地文件锁防止重复启动。SQLite 文件库用数据库路径，MySQL 用本机数据目录。不同主机或不同锁路径不互斥，MySQL 也不会自动提供跨进程执行权。

| 场景 | 行为 |
| --- | --- |
| 同一会话中第二个不同请求 | 返回 HTTP 409，正在回答时也不允许删除该会话 |
| 相同 request_id 与相同请求体 | 返回已有 run 的最新一次执行流，没有第二次推理 |
| 同一 request_id 用于不同内容或会话 | HTTP 409。客户端每次新问题生成新 ID，网络重试复用旧 ID |
| 不同会话 | 可并发运行。MAX_RUNS 默认 16，超限返回 429 和 Retry-After |
| 一轮内多个独立查询 | 先检查权限、参数、重复项和预算，再并行执行。按模型调用顺序合并，引用编号与完成顺序无关 |
| 依赖前一步结果的查询 | 放到下一轮。当前只注册读取类工具，增加写工具前需额外设计幂等键与写入确认 |
| 模型与工具容量 | LLM、视觉、联网、检索、重排的默认并发上限分别是 8、3、5、4、1。普通资源最多等待 5 秒，在线重排繁忙时保留初排。CPU 检索超时后，后台计算结束才释放许可 |

每次请求默认最多执行 180 秒。会话执行权覆盖读取上下文、调用工具和提交最终回答。SQL 事务只包围各次短读写，等待模型时不持有数据库写锁。聊天完成时，用户消息、助手消息、done 和终态在同一事务内提交。摘要基于旧快照异步生成，通过会话代次和版本条件更新覆盖游标，原始消息保留。

## 中断时该调用哪个接口？

POST /api/chat 支持可选的 request_id（8 到 128 个字母、数字、下划线或连字符）。响应头 X-Run-ID 和每个持久化事件中的 run_id 都可标识任务。前端在获取响应头失败时复用同一个请求标识重试一次。流中断后按 seq 最多重连三次。

```bash
base=http://127.0.0.1:8000/api
curl -iN "$base/chat" -H 'Content-Type: application/json' \
  -d '{"session_id":"example_001","request_id":"example_turn_001","question":"请根据知识库回答：什么是 RAG？","web_search_enabled":false}'
```

将响应中的编号赋给 rid。以下命令按场景选择，已取消的任务不能恢复。

```bash
curl "$base/runs/$rid"                      # 查看状态和最后持久化序号
curl -N "$base/runs/$rid/events?after=0"    # 读取完整事件流，可改为最后收到的序号
curl -X POST "$base/runs/$rid/cancel"       # 主动停止生成
curl -N -X POST "$base/runs/$rid/resume"   # 恢复失败或中断的任务
```

- 断开 HTTP 连接只结束订阅，生产任务继续运行。批量提交前合并相邻、同类且无额外元数据的文本增量，再分配递增序号。每批最多缓冲 24 个增量，遇到非文本事件立即提交。重连得到序号之后的已提交事件并跟随新事件。
- 异常退出后，下一次启动在一个事务中更新任务状态、序号并写入 `interrupted` 事件。已提交的中断事件不会重复生成。历史轨迹包含错误，完整文本增量仍从事件接口读取。
- 终止事件若标有 `resumable=false`，请重新提问。预算拒绝为 `budget_exceeded`，按量限制下未能结算为 `budget_unconfirmed`。引用文档已撤回或被替换时返回 `document_expired`。清单暂不可读为 `publication_unavailable`，执行图未达终态为 `graph_incomplete`，可在排除故障后尝试恢复。
- 进程退出后，用户通过 resume 显式恢复。会话已有更新的请求、关键策略或模型配置发生变化时，服务拒绝恢复。配置指纹覆盖重排模型、候选数、阈值和模型预算等执行参数，密钥轮换不会影响指纹。使用同一个 LangGraph thread_id 恢复已完成的节点和工具分项结果。恢复从最近的持久化边界开始，生成到一半的文本要重新生成。新一轮 run 事件标有 resumed，下游应清空上次未完成的回答。
- 外部调用完成到数据库提交之间发生崩溃，仍可能重试该调用。重复计费无法完全排除。请求幂等只在记录保留期间有效。停止本地任务也不保证上游立刻停止计费。
- 请求、图片、消息、事件、失败快照均可能包含敏感数据。服务部署在内网受信网络，访问范围由上游网关统一管控。删除会话会删除 SQL 中对应的消息、任务、事件，同时清理该会话的视觉缓存。原始迁移文件的清理取决于下方配置。

## 本地存储和可选 MySQL

默认在 DATA_DIR 下创建 roma.db，使用 SQLite WAL。多个读者可以并发访问，仍只有一个写者。首次启动会把已有的 sessions 子目录从 JSONL、摘要和执行轨迹导入 SQL。每个子目录有独立迁移记录。原文件保留，重启不重复导入。迁移前备份，切换数据库不会复制另一数据库中的新消息。

`PURGE_LEGACY_FILES` 默认关闭。开启后，手动删除或按保留期清理会话时，仅对有导入记录的会话删除 `data/sessions/<sid>/` 下的 `messages.jsonl`、`archive.jsonl`、`trace.jsonl` 和 `summary.md`，保留其他文件和 SQL 导入标记。此开关不会自动扫描过去已删除的会话。文件清理在 SQL 事务后执行，失败时排除文件权限问题并再次删除该会话即可重试。

**已有 MySQL 库升级。** `graph_writes` 主键为 `(rid, cid, task, idx)`。仅排序用的 `path` 在新库中为 LONGTEXT。SQLAlchemy 的 `create_all` 不会改动已有列。使用 `SHOW COLUMNS FROM graph_writes LIKE 'path';` 检查列类型。仅当结果为 `varchar(128)` 时，完成旧任务、停止写入并备份，再对目标 MySQL 库执行下面的扩列操作。SQLite 无需迁移。

```sql
ALTER TABLE graph_writes MODIFY COLUMN path LONGTEXT COLLATE utf8mb4_bin NULL;
```

下面的本机示例需要 Docker Compose，使用 MySQL 8.4。使用随机十六进制密码避免 URL 编码问题。首次启动后保留密码，复用数据卷时不要重新生成。远程数据库应使用受信任的 TLS 连接。

```bash
export MYSQL_PASSWORD="$(openssl rand -hex 20)"
docker compose up -d --wait mysql
docker compose exec -T mysql cat /var/lib/mysql/public_key.pem > data/mysql-public.pem
export MYSQL_PUBLIC_KEY="$PWD/data/mysql-public.pem"
export DATABASE_URL="mysql+asyncmy://roma:$MYSQL_PASSWORD@127.0.0.1:3306/roma"
python -m uvicorn app.main:app --workers 1
```

## 复测

先完成 FAQ 建库，再在仓库根目录运行。脚本写入 data/eval_runs。固定改写集包含 100 个不同的用户问法，不修改检索库。使用 build_l4 可另行生成问题，会调用付费模型。正式对照时固定输入文件。

```bash
python -m unittest discover -s tests -v
python -m app.eval.run_index --n 100
python -m app.eval.run_load
python -m app.eval.run_routing
python -m app.eval.run_routing --calibrate  # 默认 BGE Dense，关闭重排，输出到终端
for mode in bm25 dense hybrid rrf; do
  python -m app.eval.run_retrieval_v2 --pipeline "$mode" --top-k 4 \
    --set app/eval/fixtures/l4_100.json --json-out "data/eval_runs/v6/$mode.json" || break
done
RERANK_ENABLED=true RERANK_CANDIDATES=6 RERANK_MAX_LENGTH=128 python -m app.eval.run_adaptive
```

run_index 对照当前实现每批 1 和 64 条，使用临时目录。run_load 在回环地址启动临时服务，使用模拟 LLM 和真实 SSE、SQLite，逐一核对每个会话的消息。MySQL 测试只对专用空库设置 ROMA_TEST_DB，命令为 python -m unittest discover -s tests -p test_runtime.py。不要让测试指向正在使用的数据库。

以下命令要求另行启动评测服务，会产生模型及裁判费用并写入会话。

```bash
python -m app.eval.run_e2e --n 3 --seed 42 --out data/eval_runs/v6/required.json
python -m app.eval.run_e2e --natural --n 3 --seed 42 --out data/eval_runs/v6/natural.json
python -m app.eval.run_dialogue --n 3 --out data/eval_runs/v6/dialogue.json
```

## 待办

- [ ] 使用相同负载和预热条件对照旧版循环与 LangGraph 执行图的延迟、写入量和恢复开销。

[模型预算控制与图片转换实验](vision-budget.md)
