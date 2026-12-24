# FAQ 检索与问答实测

在同一份 1,293 条 FAQ 上，用 BGE-small-zh-v1.5 批量建立隔离 Chroma 索引。未载入文档。检索集为 12 条由 Qwen 改写的 L4 问题，每题一个目标 FAQ，无额外标注的难负例。每多命中一题，命中率就变化 8.33 个百分点。

|策略|首位命中|前四命中|MRR@4|平均耗时 ms|P95 ms|
|---|---:|---:|---:|---:|---:|
|bm25|7/12|7/12|0.583|16.7|50.5|
|dense|7/12|8/12|0.625|95.2|222.8|
|hybrid|7/12|8/12|0.625|1920.5|2477.7|
|rrf|8/12|9/12|0.694|1821.5|3714.0|
|hybrid_rerank|10/12|10/12|0.833|34217.1|41653.6|

Hybrid 合并两路候选后按向量相似度排序，RRF 按两路排名融合。每路最多取 20 条。Hybrid 重排使用 BGE-reranker-v2-m3，输入截断到 128 tokens，长答案可能丢失后半段。每种策略预热一次。CPU 同期有其他索引工作，耗时只供排查瓶颈，不能用来承诺线上延迟。

## 端到端

另外抽取 3 条 FAQ 原题（seed 42），带“请根据知识库回答”前缀，通过真实 /api/chat 请求验证 Dense 默认路径。qwen3.7-plus 调用知识库工具，3 条都检索并引用了目标 FAQ，模型裁判均判通过。平均首字耗时 6.93 秒，P95 总耗时 20.52 秒。仅验证指定检索的基本流程，未覆盖自主路由、图片、文档、无答案问题和人工验收。

## 复核

当前工作区的 data/eval_runs/retry/ 保存 queries.json、各策略同名 JSON 和 dense_e2e.json。该目录为本地运行产物。复测需先准备相同 FAQ 索引和问题文件。在仓库根目录运行以下命令可复核质量指标，命令未单独预热。端到端命令需要先启动默认 Dense 服务。

```bash
out=data/eval_runs/retry
for mode in bm25 dense hybrid rrf hybrid_rerank; do
  RERANK_MAX_LENGTH=128 python -m app.eval.run_retrieval_v2 --set "$out/queries.json" --pipeline "$mode" --top-k 4 --json-out "$out/$mode.repeat.json"
done
python -m app.eval.run_e2e --n 3 --seed 42 --out "$out/dense_e2e.repeat.json"
```

- FAQ SHA256 `c0e5f204380ba5f0f143cd5a2a9f88bc9b74a091cea63108e231b9618ba43fbf`
- 问题集 SHA256（JSON 按键排序后计算） `7084c31dfbfe61cc25f30fc9f9d654beb0798e58f90255f06afe2fed39940f89`

## 默认目录启动复核

默认目录逐条建库耗时约 18 分钟，同期运行评测。新增 1,293 条，失败 0 条。重启后跳过全部未变化记录，/health/ready 返回 HTTP 200，Dense 模式就绪。
