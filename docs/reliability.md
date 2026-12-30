# 研发知识助手的可靠性实验

企业场景中，同一份 DSL 在不同终端可能有不同表现。使用者需要结合规范、版本和历史工单判断解决方案能否复用。公开项目保留文档和 FAQ 两类输入，用原来的 1,293 条 Agent 面试问答验证检索、工具调用和证据传递。题库没有真实平台、工单版本和线上用户分布，不能据此估算企业故障解决率。截图诊断属于个人版本的扩展。

## 从故障到验证

| 现象 | 修改 | 怎样复现或验证 |
|---|---|---|
| 应用能打开，FAQ 入库却全部失败 | 分开报告存活和索引就绪状态 | 空目录启动 BM25，live 返回 200，ready 返回 503 |
| Agent 产生了来源，聊天接口丢弃了事件 | 转发并记录 sources 和 web_sources | 检查 SSE 中的编号、FAQ ID 和 result_check |
| BM25 扩池命中 FAQ 时只有问题 | 题面用于分词，完整问答用于生成 | 对比候选的 question 与 text |
| 引用编号不存在仍给召回分 | 要求编号有效且裁判认为证据支持陈述 | 测试中引用 99，只有资料 1，精确率与召回率均为 0 |
| 同一轮多个工具调用可能绕过轮次限制 | 每次实际执行前检查权限和剩余次数 | 单轮请求两个工具，将上限设为 1 |

## 快速复验

从项目根目录激活安装了 requirements.txt 的 Python 3.12 环境。下面的测试不需要模型密钥。

```bash
python -m unittest discover -s tests -v
python -m app.eval.run_retrieval_v2 --pipeline bm25 --smoke 50 --json-out data/eval_runs/smoke.json
RETRIEVAL_MODE=bm25 python -m uvicorn app.main:app --port 8000
```

另开终端请求 `curl -fsS http://127.0.0.1:8000/health/ready`。这里记录启动同步结果，不能验证远端模型连通性。BM25 仅索引 FAQ，跳过文档扫描、Chroma 写入和模型下载。切换模式后重启服务。生成答案仍需配置 LLM_API_KEY。

原题自检使用固定抽样，查询与索引题面相同。检索命中只说明链路工作正常。正式比较需使用相同的改写集和知识库快照，先确认向量索引完整。若没有改写集，可按原项目说明运行 build_retrieval_set，生成改写会调用模型。保留生成后的文件，不在各组间重新抽题。

```bash
for mode in bm25 dense hybrid rrf hybrid_rerank; do
  python -m app.eval.run_retrieval_v2 --pipeline "$mode" --top-k 4 \
    --set data/eval_retrieval_set.json --json-out "data/eval_runs/$mode.json" || break
done
```

- dense 是默认向量路径。hybrid 用 BM25 扩池后按余弦排序。rrf 用两个排名的倒数和排序，常数为 60。hybrid_rerank 使用交叉编码器，重排失败时评测中止，避免误报。
- L3 复用了 L1 查询，只增加近邻负例。单选率单独用向量模型计算，不代表各检索器的判别率。BM25 跳过该项。
- 报告保留 FAQ 和问题集指纹、版本与模型配置。提交有未保存的修改时，请同时保留代码差异。历史 README 的分数未在本轮复现。

在线 hybrid 在稀疏索引构建失败后使用稠密候选，RRF 保持报错。两种模式在 `SPARSE_RETRY_SECONDS` 冷却期内都不会重复全量构建，默认 60 秒。稀疏候选无法取得匹配维度的向量时，在线检索跳过失配项，严格评测报错。显式指定 `use_rerank` 只控制是否重排，严格失败和全候选重排分别由 `strict` 和 `full_rerank` 控制。

## 对比工具策略

启动服务后在同一代码与配置环境运行。会产生问答与模型裁判的费用，每条样本使用独立会话并写入服务端历史。建议使用独立评测实例，避免混入日常会话。

```bash
python -m app.eval.run_e2e --n 20 --seed 42 --out data/eval_runs/required.json
python -m app.eval.run_e2e --n 20 --seed 42 --natural --out data/eval_runs/natural.json
```

默认加上“请根据知识库回答”，测明确约束的执行。natural 使用原题，测自主检索。两组均禁用联网。工具准确率只检查成功完成请求中调用的工具集合是否恰好为 kb_search，不能代表多工具路由总体准确率。若原题不需要检索，该指标仍按 FAQ 任务约定计分。

严格任务成功要求命中并引用原 FAQ、没有越界编号、工具选择符合预期、正确性和完整性两项均得 1。裁判按参考答案给 0、0.5 或 1。默认使用与生成相同配置的模型，存在偏好偏差，发布结论前应人工复核。编号有效不保证语义支持，逐句支持度由 run_citation 单独评估。

请求失败按任务失败计入。裁判失败使整体任务成功率为 null，部分失败时命令以非零状态退出。P95 含失败请求，不含裁判时间。成本来自服务端 done 事件，缺少计费信息时不估算，不含离线裁判和后台记忆压缩费用。原题实验也不能证明对真实改写问题的泛化能力。

## 执行策略与代价

| 环境变量 | 默认 | 行为 |
|---|---|---|
| AGENT_POLICY | true | 对常见中文来源要求、时效问题、历史图片追问执行规则。关闭后保留联网禁令 |
| QUERY_REWRITE | true | 对含指代的追问补充上轮问题，允许依据缺失点自动补查本地资料 |
| EVIDENCE_CHECK | true | 普通路径在中相关度、未校准预查或补查缺口时检查覆盖，严格路径始终检查 |
| SEMANTIC_ROUTING | true | 默认 BGE Dense 下启用预检索和相关度筛选 |
| ROUTE_MIN_OVERLAP | 0.35 | 仅 FAQ 单轮场景，低于阈值跳过可选预检索，设为 0 关闭 |
| ANSWER_MODE | auto | 默认按需拆题，fast 保持整句检索，strict 或单次 force_verify 开启逐条核验 |
| MAX_TOOL_CALLS | 6 | 单次请求的工具执行总上限，另外受 SEARCH_MAX_ROUNDS 和连续无进展限制 |
| TOOL_TIMEOUT_SECONDS | 20 | 单次工具和证据检查等待上限，后台同步工作可能继续运行 |

### 向量查询前的题面筛选

对同一份索引和评测题分别执行下面两条命令。两次都只查 FAQ 集合，使用相同的 Dense 评分配置。

```bash
ROUTE_MIN_OVERLAP=0 python -m app.eval.run_routing --calibrate > /tmp/route-before.json
ROUTE_MIN_OVERLAP=0.35 python -m app.eval.run_routing --calibrate > /tmp/route-after.json
```

比较两份报告的 `calibration.configured_holdout`，检查 `search_attempt.fp` 是否减少，同时检查 `search_attempt.tp`、`admitted.tp` 与 `gold_in_admitted_top4` 有无下降。`skipped_by_overlap` 将提前排除的知识题与对照题分开计数。这里保持线上分数阈值固定，避免把重新拟合的影响计入查询前筛选。

筛选复用所有标准化 FAQ 题面建立的相邻字符对索引。先按通用提问用语分段，再用命中题面索引的去重字对数除以全部去重字对数。它只评估主题词在题库中的覆盖程度，不进行向量编码。含英文字母、数字或不足两个有效字对的问句不参与。0.35 是根据训练组选择的启发式下限，不参与之后的余弦阈值网格搜索。真实使用时尤其要复核口语化同义替换、短问题和新术语的漏查风险。

### 检索路由校准

在已同步 FAQ 的实例目录执行 `python -m app.eval.run_routing --calibrate`。只使用本地索引与固定评测问题，不调用生成模型，也不写回阈值。将 L4、域外问题、禁止查库及直接处理类对照分组，组内从 0 起偶数序号用于拟合，奇数留出。仅训练组参与选参。报告同时输出拟合参数与当前配置的留出结果。

- `ROUTE_MIN_SCORE=0.56` 按训练组有候选问题的 F1 选择。首位余弦分低于它时整批剔除。
- `ROUTE_HIGH_SCORE=0.64` 和 `ROUTE_MIN_GAP=0.02` 要求首位同时满足分数和领先幅度。训练组中至少 8 题且首位命中率至少 90% 时优先覆盖更多问题。单条候选没有分差，达到下限也只归入中等相关度。
- 仅对 `BAAI/bge-small-zh-v1.5`、Dense、关闭重排且整批来自 FAQ 的结果使用上述阈值。混合文档或评分方式变化时标记未校准。语义预检索遇到未校准批次时默认检查证据。更换语料或模型后要重新评估。
- `required_only` 统计强制首查，`search_attempt` 计入预检索，`admitted` 衡量筛选后的候选保留。各自报告混淆矩阵和精确率、召回率、F1、误检率、漏检率。未执行后续模型决策。目标资料命中单独计算，详见[实测记录](runtime-results.md)。

### 证据与逐条核验

证据检查与草稿使用本轮已收集的资料，逐条核验只取草稿引用的资料。每次请求按 `CONTEXT_TOKENS - OUTPUT_TOKENS` 的输入预算单独裁剪，资料按共享宽度截断并标注 `…[截断]`。核验片段逐行按 240 字符切分编号。证据检查和核验各自使用 `VERIFICATION_TIMEOUT_SECONDS`，默认 60 秒。工具仍使用 `TOOL_TIMEOUT_SECONDS`，默认 20 秒。两者都受任务总时限约束。覆盖检查要求每个判为已覆盖的子问题都关联本轮有效来源。若仍缺资料，可按缺口补查，再用更新的证据重判。若缺少用户条件则追问。判断异常停止生成。截断可能丢失限定条件，模型也可能漏拆子问题。

严格草稿最多 12 行、6,000 字符，每行应写一个事实并以有效资料编号结尾。核验模型检查完整性和逐行支持关系，返回支持片段的编号。程序核对行号、资料归属及原文片段是否存在。引用错误或证据不支持时最多修正一次。核验模型也可能误判，无法证明原资料本身正确。[回答模式与事件](runtime.md#回答模式与事件)

运行 `python -m app.eval.run_reliability --live` 会用配置的模型分别检验覆盖判断和陈述支持，正常完成需 8 次付费模型调用，另 1 项由本地规则拦截。离线评测独立计费。结果写入 `data/eval_runs/reliability.json`，分别统计误放、误拒和调用异常。任一样例不符合预期时退出码非零。

## 视觉评测

仅测 [OCR 与多图对比的转换质量、耗时和用量](vision-budget.md)。

## 面试复盘

- 如何定位“服务正常却查不到答案”？先查启动索引计数，再看工具事件、候选 ID 和 SSE 来源是否完整，最后检查回答中的引用。
- 为什么区分工具轮数与调用次数？模型一轮可并发提出多个调用，执行器逐个校验，拒绝的调用也必须回填对应 tool_call_id。
- 怎样判断额外证据检查值得开启？同题比较补查前后的正确性、失败率、P95 和每次成功成本，并人工检查被错误拒绝的样本。
