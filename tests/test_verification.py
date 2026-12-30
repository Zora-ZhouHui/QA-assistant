import asyncio
import json
import unittest
from unittest.mock import AsyncMock, patch

from test_reliability import Script

from app.agent.loop import AgentService, replay
from app.agent.policy import policy_for, split_queries
from app.services.retrieval.admission import classify
from app.agent.routing import QuestionIndex
from app.agent.tools import TOOL_EXECUTORS
from app.agent.verification import claims
from app.config import settings
from app.core.contracts import SessionMemory
from app.eval.run_routing import metrics

ENOUGH = '{"status":"sufficient","coverage":[{"point":"限制","sources":[1]}]}'
GOOD = '{"complete":true,"checks":[{"id":1,"supported":true,"evidence":["1:1"]}]}'
BAD = '{"complete":true,"checks":[{"id":1,"supported":false,"evidence":[]}]}'
CLAIM = "上限为三次。[资料1]"
WRONG = "上限为九次。[资料1]"


def hits(*scores):
    return [
        dict(id=str(i), collection="faq", text="上限为三次。", score=score)
        for i, score in enumerate(scores)
    ]


def tokens(events):
    return "".join(e["content"] for e in events if e["type"] == "token")


class Verification(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        for name, value in dict(
            semantic_routing=True,
            answer_mode="auto",
            agent_policy=True,
            retrieval_mode="dense",
            rerank_enabled=False,
            embedding_model="BAAI/bge-small-zh-v1.5",
            route_min_overlap=0.35,
            route_min_score=0.56,
            route_high_score=0.64,
            route_min_gap=0.02,
            evidence_check=True,
        ).items():
            self.enterContext(patch.object(settings, name, value))
        self.kb = AsyncMock(return_value=dict(kb_results=hits(0.86, 0.68)))
        self.enterContext(patch.dict(TOOL_EXECUTORS, kb_search=self.kb))

    async def run_case(self, *responses, q="上限是多少？", force=True):
        with patch("app.agent.loop.get_llm_client", return_value=Script(*responses)):
            return [e async for e in AgentService().run_stream(q, force_verify=force)]

    def test_thresholds_are_backend_scoped(self):
        self.assertEqual(classify(hits(0.64, 0.62))["band"], "high")
        self.assertEqual(classify(hits(0.8, 0.79))["band"], "medium")
        self.assertEqual(classify(hits(0.9))["band"], "medium")
        self.assertEqual(classify(hits(0.55, 0.20))["band"], "low")
        self.assertEqual(classify([dict(collection="docs", score=0.2)])["band"], "uncalibrated")
        for score in (None, "0.9", float("nan"), float("inf")):
            self.assertEqual(classify(hits(score))["band"], "uncalibrated")
        for attr, value in [
            ("rerank_enabled", True),
            ("retrieval_mode", "bm25"),
            ("embedding_model", "other"),
        ]:
            with patch.object(settings, attr, value):
                self.assertEqual(classify(hits(0.34, 0.31))["band"], "uncalibrated")
                self.assertNotEqual(policy_for("怎么制作意面？", False, False).reason, "probe")

    def test_routing_metrics(self):
        rows = [
            dict(positive=True, x=True),
            dict(positive=True, x=False),
            dict(positive=False, x=True),
        ]
        r = metrics(rows, lambda row: row["x"])
        self.assertEqual((r["precision"], r["recall"], r["f1"], r["fpr"]), (0.5, 0.5, 0.5, 1))

    def test_prefilter_scope_and_short_questions(self):
        index = QuestionIndex(["如何让请求队列保持稳定？"])
        with patch("app.agent.policy.question_index", return_value=index):
            q = "如何安排南极观鲸行程？"
            self.assertEqual(policy_for(q, False, False).reason, "probe")  # unknown or mixed
            index.faq_only = True
            self.assertEqual(policy_for(q, False, False).reason, "skip_probe")
            self.assertEqual(policy_for("如何处理请求队列？", False, False).reason, "probe")
            for text in ("什么是并发？", "如何使用事务 ID？", "如何追踪 429？"):
                self.assertEqual(policy_for(text, False, False).reason, "probe")
            for text in ("仅查知识库，" + q, "自研框架" + q, "报错，" + q):
                self.assertIn("kb_search", policy_for(text, False, False).required)
            self.assertFalse(policy_for("禁止查知识库，" + q, False, False).kb)
            with patch.object(settings, "route_min_overlap", 0):
                self.assertEqual(policy_for(q, False, False).reason, "probe")

    async def test_prefilter_skips_vector_search_and_withdraws_kb_tool(self):
        index = QuestionIndex(["任务队列如何调度？"])
        index.faq_only = True
        q = "为什么候鸟每年迁徙？"
        with patch("app.agent.policy.question_index", return_value=index):
            events = await self.run_case("通用回答", q=q, force=False)
        self.kb.assert_not_awaited()
        self.assertEqual(events[0]["reason"], "skip_probe")
        self.assertFalse(events[0]["kb"])
        self.assertEqual(events[0]["overlap"], 0)
        self.assertFalse(any(e["type"] in {"kb_searching", "sources"} for e in events))
        self.assertEqual(tokens(events), "通用回答")

    async def test_prefilter_protects_force_and_history(self):
        index = QuestionIndex(["任务队列如何调度？"])
        index.faq_only = True
        q = "如何安排南极观鲸行程？"
        memory = SessionMemory(messages=[dict(role="user", content="旅行服务")])
        with patch("app.agent.policy.question_index", return_value=index):
            self.kb.return_value = dict(kb_results=[])
            forced = await self.run_case(q=q)
            self.assertEqual(forced[-1]["stop"], "missing_evidence")
            self.assertEqual(self.kb.await_count, 2)
            self.kb.reset_mock()
            with patch("app.agent.loop.get_llm_client", return_value=Script("通用回答")):
                events = [e async for e in AgentService().run_stream(q, memory=memory)]
            self.assertEqual(events[0]["reason"], "probe")
            self.kb.assert_awaited_once()

    async def test_semantic_probe_reused(self):
        events = await self.run_case(CLAIM, q="如何检测服务队列的拥塞程度？", force=False)
        self.kb.assert_awaited_once()
        self.assertEqual(events[0]["reason"], "probe")
        self.assertEqual(
            next(e["band"] for e in events if e["type"] == "retrieval_quality"), "high"
        )
        self.assertEqual(tokens(events), CLAIM)
        self.assertEqual(events[-2]["verification"], "skipped")

    async def test_empty_then_hit_still_verifies(self):
        self.kb.side_effect = [dict(kb_results=[]), dict(kb_results=hits(0.86, 0.68))]
        events = await self.run_case(ENOUGH, CLAIM, GOOD, q="请查知识库回答：重试上限是多少？")
        self.assertEqual(self.kb.await_count, 2)
        self.assertEqual(tokens(events), CLAIM)
        self.assertEqual(events[-2]["verification"], "passed")

    async def test_sparse_candidates_need_assessment(self):
        self.kb.return_value = dict(
            kb_results=[dict(text="待验证", collection="faq", requires_assessment=True)]
        )
        with patch.object(settings, "retrieval_mode", "bm25"):
            events = await self.run_case(
                '{"status":"insufficient"}', q="请查知识库回答：队列限制", force=False
            )
            self.assertEqual(events[-2]["stop"], "insufficient")
            with patch.object(settings, "evidence_check", False):
                events = await self.run_case(q="请查知识库回答：队列限制", force=False)
            self.assertFalse(any(e["type"] == "sources" for e in events))
            self.assertEqual(events[-1]["stop"], "missing_evidence")

    async def test_medium_requires_assessment(self):
        self.kb.return_value = dict(kb_results=hits(0.61, 0.59))
        events = await self.run_case(
            '{"status":"insufficient"}', q="队列满了怎么处理？", force=False
        )
        self.assertEqual(events[-2]["stop"], "insufficient")
        self.assertEqual(events[-2]["llm_calls"], 1)

    async def test_medium_followup_rechecks_after_high_hit(self):
        fresh = [dict(row, id="new" + row["id"]) for row in hits(0.86, 0.68)]
        self.kb.side_effect = [dict(kb_results=hits(0.61, 0.59)), dict(kb_results=fresh)]
        events = await self.run_case(
            '{"status":"partial","query":"队列拥塞处理"}',
            ENOUGH.replace("[1]", "[3]"),
            "上限为三次。[资料3]",
            q="队列满了怎么处理？",
            force=False,
        )
        self.assertEqual(
            [e["status"] for e in events if e["type"] == "evidence"], ["partial", "sufficient"]
        )
        self.assertEqual(tokens(events), "上限为三次。[资料3]")

    async def test_low_never_exposes_candidates(self):
        self.kb.return_value = dict(kb_results=hits(0.38, 0.31))
        for q in ["请只查知识库回答：为什么海水是咸的？", "如何设计 RAG 流程？"]:
            events = await self.run_case(q=q, force=False)
            self.assertEqual(events[-1]["stop"], "missing_evidence")
            self.assertNotIn("上限为三次", json.dumps(events, ensure_ascii=False))
        events = await self.run_case("通用答案", q="为什么海水是咸的？", force=False)
        self.assertEqual(tokens(events), "通用答案")
        self.assertFalse(any(e["type"] == "sources" for e in events))

    async def test_question_form_does_not_trigger_verification(self):
        for q in (
            "我们公司的重试上限是多少？",
            "重试上限是多少？达到后会怎样？",
            "根据知识库比较 A 和 B",
            "为什么报错，如何排查？",
        ):
            events = await self.run_case(CLAIM, q=q, force=False)
            self.assertEqual(events[-2]["verification"], "skipped")
            self.assertEqual(events[-1]["llm_calls"], 1)
        self.kb.return_value = dict(kb_results=hits(0.2))
        events = await self.run_case(q="历史工单中的重试上限是多少？", force=False)
        self.assertEqual(events[-1]["stop"], "missing_evidence")

    async def test_parallel_subqueries_share_sources_and_one_answer(self):
        parts = ["agent的记忆机制有什么", "管理记忆的方案有什么"]
        started = asyncio.Event()

        async def search(arguments):
            q = json.loads(arguments)["query"]
            if q == parts[0]:
                await asyncio.wait_for(started.wait(), 2)
            else:
                started.set()
            rows = hits(0.86, 0.68)
            rows[0]["id"] = q
            return dict(kb_results=rows)

        self.kb.side_effect = search
        events = await self.run_case(CLAIM, q="？".join(parts), force=False)
        self.assertEqual([e["query"] for e in events if e["type"] == "kb_searching"], parts)
        docs = [d for e in events if e["type"] == "sources" for d in e["documents"]]
        self.assertEqual([d["id"] for d in docs], [parts[0], "1", parts[1]])
        self.assertEqual([d["index"] for d in docs], [1, 2, 3])
        self.assertEqual(events[-1]["llm_calls"], 1)
        self.assertEqual(events[-2]["verification"], "skipped")

    async def test_subqueries_respect_budget_and_fast_mode(self):
        q = "如何绑定事件？如何取消事件"
        for options in (
            dict(max_tool_calls=1),
            dict(answer_mode="fast"),
            dict(query_rewrite=False),
        ):
            with patch.multiple(settings, **options):
                events = await self.run_case(CLAIM, q="只查知识库，" + q, force=False)
                self.assertEqual([e["query"] for e in events if e["type"] == "kb_searching"], [q])
        self.assertEqual(
            split_queries("组件 " + q, q, 2), ["组件 如何绑定事件", "组件 如何取消事件"]
        )
        pair = "如何绑定事件；如何取消事件"
        self.assertEqual(split_queries(pair, pair, 2), pair.split("；"))
        for text in (
            "如何配置？请简洁回答",
            "如何配置？？",
            "https://example.com?a=123",
            "如何配置？如何配置？",
        ):
            self.assertEqual(split_queries(text, text, 3), [])

    async def test_empty_subqueries_both_retry(self):
        self.kb.side_effect = [{}, {}, dict(kb_results=hits(0.9, 0.6)), {}]
        events = await self.run_case(CLAIM, q="只查知识库，如何绑定事件？如何取消事件", force=False)
        self.assertEqual(
            [e["query"] for e in events if e["type"] == "kb_searching" and e["round"] == 2],
            ["绑定事件", "取消事件"],
        )
        self.assertEqual(tokens(events), CLAIM)

    async def test_empty_branch_cannot_bypass_assessment(self):
        self.kb.side_effect = [dict(kb_results=hits(0.61, 0.6)), {}]
        events = await self.run_case(
            ENOUGH, CLAIM, q="只查知识库，如何绑定事件？如何取消事件", force=False
        )
        self.assertEqual([e["status"] for e in events if e["type"] == "evidence"], ["sufficient"])
        self.assertEqual(events[-2]["verification"], "skipped")

    async def test_no_probe_when_forbidden(self):
        for q in ["禁止使用知识库，怎么处理报错？", "请翻译：怎么处理报错？", "你好"]:
            await self.run_case("ok", q=q, force=False)
        blocked = await self.run_case(q="不要查知识库，怎么处理报错？")
        self.assertEqual(blocked[-1]["stop"], "missing_evidence")
        self.kb.assert_not_awaited()

    async def test_verified_only_after_repair(self):
        events = await self.run_case(ENOUGH, WRONG, BAD, CLAIM, GOOD)
        self.assertEqual(tokens(events), CLAIM)
        self.assertNotIn(WRONG, json.dumps(events, ensure_ascii=False))
        self.assertEqual(
            [e["status"] for e in events if e["type"] == "verification"], ["unsupported", "passed"]
        )
        self.assertEqual(events[-2]["llm_calls"], 5)
        self.assertEqual(events[-1]["usage"]["total_tokens"], 15)
        self.assertEqual(events[-2]["verification"], "passed")
        self.kb.assert_awaited_once()

    async def test_bad_citations_bounded_repair(self):
        events = await self.run_case(ENOUGH, "未经证实", "仍然不对[资料99]")
        self.assertEqual(events[-2]["stop"], "verification_failed")
        self.assertEqual(events[-2]["llm_calls"], 3)
        self.assertNotIn("未经证实", tokens(events))
        self.assertNotIn("仍然不对", tokens(events))

    async def test_strict_invalid_verdict_fails_closed(self):
        for verdict in [
            GOOD.replace('"1:1"', '"2:1"'),
            GOOD.replace('"1:1"', '"1:99"'),
            GOOD.replace('"id":1', '"id":2'),
            GOOD.replace('"complete":true', '"complete":false'),
        ]:
            events = await self.run_case(ENOUGH, CLAIM, verdict, CLAIM, verdict)
            self.assertEqual(events[-2]["stop"], "verification_failed")
            self.assertNotIn(CLAIM, tokens(events))
        events = await self.run_case(ENOUGH, CLAIM, "not json")
        self.assertEqual(events[-2]["verification"], "check_failed")
        self.assertEqual(events[-2]["llm_calls"], 3)

    async def test_missing_point_or_unsupported_source(self):
        for response in [
            '{"status":"sufficient"}',
            ENOUGH.replace("[1]", "[]"),
            ENOUGH.replace("[1]", "[99]"),
        ]:
            events = await self.run_case(response)
            self.assertEqual(events[-2]["stop"], "check_failed")

    async def test_verification_timeout_is_independent_of_tool_timeout(self):
        with (
            patch.multiple(settings, tool_timeout_seconds=5, verification_timeout_seconds=30),
            patch("app.agent.flow.asyncio") as clock,
        ):
            clock.wait_for = AsyncMock(wraps=asyncio.wait_for)
            events = await self.run_case(ENOUGH, CLAIM, GOOD)
            self.assertEqual([call.args[1] for call in clock.wait_for.await_args_list], [30, 30])
        self.assertEqual(tokens(events), CLAIM)
        self.assertEqual(events[-2]["verification"], "passed")

    async def test_timeout_does_not_release_draft(self):
        with patch("app.agent.flow.verify_claims", side_effect=asyncio.TimeoutError):
            events = await self.run_case(ENOUGH, WRONG)
        self.assertNotIn(WRONG, tokens(events))
        self.assertEqual(events[-2]["stop"], "verification_failed")

    def test_prevent_replay_of_private_draft(self):
        self.assertFalse(list(replay(dict(strict=True, draft=WRONG, answer=CLAIM))))
        self.assertFalse(claims("[资料1]。", [dict(index=1)]))
        self.assertFalse(claims("没有引用\n" + CLAIM, [dict(index=1)]))
