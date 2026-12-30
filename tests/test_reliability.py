import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
from fastapi.testclient import TestClient

from app.agent.loop import AgentService
from app.agent.policy import contextual_query, policy_for
from app.agent.state import AgentState, tool_query
from app.agent.tools import TOOL_EXECUTORS
from app.config import settings
from app.core.contracts import SessionMemory
from app.eval.run_citation import precision_recall
from app.eval.run_e2e import evaluate, summarize
from app.eval.run_vision import compare, content_match
from app.main import app
from app.services.faq_loader import load_all_faqs
from app.services.retrieval.faq_bm25 import faq_index
from app.services.retrieval.pipeline import reciprocal_rank_fusion


class Script:
    def __init__(self, *responses):
        self.responses = iter(responses)

    async def stream_chat_with_tools(self, messages, tools):
        response = next(self.responses)
        if isinstance(response, list):
            yield dict(type="tool_calls", calls=response)
        else:
            yield dict(type="token", content=response)
        yield dict(type="usage", usage=dict(total_tokens=3))


def call(name, query):
    return dict(
        id=query, type="function", function=dict(name=name, arguments=json.dumps(dict(query=query)))
    )


class Checks(unittest.TestCase):
    def test_citation_with_source_count_range(self):
        claim = dict(cited=[1], attributable=True, supported=True)
        self.assertEqual(precision_recall([claim], range(1, 2)), (1, 1))
        self.assertEqual(precision_recall([claim], range(1, 1)), (0, 0))

    def test_citation(self):
        claim = dict(cited=[99], attributable=True, supported=False)
        self.assertEqual(precision_recall([claim]), (0, 0))
        claim["supported"] = True
        self.assertEqual(precision_recall([claim], {1}), (0, 0))
        self.assertEqual(precision_recall([claim], {99}), (1, 1))
        claim["supported"] = "false"
        with self.assertRaises(ValueError):
            precision_recall([claim])

    def test_compare_fixtures(self):
        self.assertTrue(content_match("ocr", "a  b", ["a b"]))
        self.assertFalse(content_match("ocr", "ab", ["a b"]))
        self.assertFalse(content_match("design_compare", "右移", ["变红"]))
        images, _, gold = compare(4)
        self.assertEqual(gold, ["不变", "右移"])
        self.assertEqual(images[0], images[1])
        self.assertNotEqual(images[1], images[2])

    def test_state(self):
        state = AgentState()
        doc = dict(text="test", id="1")
        self.assertEqual(state.add("kb_search", "q", [doc, doc], 1)[0]["index"], 1)
        self.assertFalse(state.add("kb_search", "other", [doc], 2))
        self.assertEqual(state.citation_check("[资料1][资料2]")["invalid"], [2])
        self.assertFalse(tool_query('{"query":42}'))
        self.assertFalse(tool_query("[]"))

    def test_rewrite(self):
        memory = SessionMemory(messages=[dict(role="user", content="什么是 ReAct")])
        self.assertIn("ReAct", contextual_query("它有哪些缺点", memory))
        self.assertFalse(policy_for("只根据知识库回答", True, False).web)

    def test_source_policy(self):
        for q in ("不要用知识库", "请勿使用内部题库", "不用本地知识库"):
            policy = policy_for(q, True, False)
            self.assertFalse(policy.kb, q)
            self.assertNotIn("kb_search", policy.required)
        for q in ("只查本地文档", "仅依据公司内部知识库", "只看知识库"):
            policy = policy_for(q, True, False)
            self.assertFalse(policy.web, q)
            self.assertEqual(policy.required, ("kb_search",))

    def test_single_sigmoid_rerank(self):
        from app.services.retrieval.rerank import CrossEncoderReranker

        class Scores:
            def predict(self, pairs, activation_fn, **kwargs):
                return activation_fn([-2.0, 2.0])

        reranker = CrossEncoderReranker("test")
        reranker._model = Scores()
        rows = reranker.rerank("q", [{"text": "one"}, {"text": "two"}], 2)
        self.assertEqual([row["score"] for row in rows], [0.8808, 0.1192])
        self.assertEqual(rows[0]["text"], "two")

    def test_rrf(self):
        a, b, c = [dict(id=n) for n in "abc"]
        result = reciprocal_rank_fusion([a, b], [c, b])
        self.assertEqual([i["id"] for i in result], list("bac"))

    def test_index_excludes_private_runtime_files(self):
        from app.services.indexer import scan_knowledge_files

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(settings, "data_dir", Path(directory)),
            patch.object(settings, "database_url", ""),
        ):
            root = Path(directory)
            for name in (
                "embedding_model.txt",
                "sessions/abc/summary.md",
                "vision_cache/abc.txt",
                "eval_runs/report.md",
                "chroma/log.txt",
                "faq_cache/item.md",
                "knowledge/guide.md",
            ):
                file = root / name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text("test", encoding="utf8")
            self.assertEqual(scan_knowledge_files(), [root / "knowledge/guide.md"])

    def test_missing_index(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(settings, "data_dir", Path(directory)),
            patch.object(settings, "database_url", ""),
            patch.object(settings, "retrieval_mode", "bm25"),
        ):
            with TestClient(app) as client:
                self.assertTrue(client.get("/health/live").is_success)
                self.assertEqual(client.get("/health/ready").status_code, 503)
        faq_index.cache_clear()


class Flows(unittest.IsolatedAsyncioTestCase):
    async def stream(self, question, *responses):
        with patch("app.agent.loop.get_llm_client", return_value=Script(*responses)):
            return [e async for e in AgentService().run_stream(question)]

    async def test_block(self):
        web = AsyncMock()
        with patch.dict(TOOL_EXECUTORS, web_search=web):
            events = await self.stream("不要联网", [call("web_search", "a")], "ok")
        web.assert_not_awaited()
        self.assertIn("guard", [e["type"] for e in events])

    async def test_local_ban(self):
        kb = AsyncMock()
        with patch.dict(TOOL_EXECUTORS, kb_search=kb):
            await self.stream("不要查询知识库", [call("kb_search", "a")], "ok")
        kb.assert_not_awaited()

    async def test_instruction_not_used_as_query(self):
        kb = AsyncMock(return_value={})
        with patch.dict(TOOL_EXECUTORS, kb_search=kb):
            await self.stream("请根据知识库回答：ZXQ998XYZZ？")
        self.assertEqual(json.loads(kb.await_args.args[0])["query"], "ZXQ998XYZZ？")

    async def test_empty(self):
        with patch.dict(TOOL_EXECUTORS, kb_search=AsyncMock(return_value={})):
            events = await self.stream("请根据知识库回答这个问题")
        self.assertEqual(events[-1]["stop"], "missing_evidence")

    async def test_empty_retry_keeps_scope_and_code(self):
        for miss in ({"kb_results": []}, {"error": "low_relevance"}):
            kb = AsyncMock(
                side_effect=[miss, dict(kb_results=[dict(id="x", text="事件绑定 XR8991")])]
            )
            with (
                patch.dict(TOOL_EXECUTORS, kb_search=kb),
                patch.multiple(settings, retrieval_mode="dense", answer_mode="fast"),
            ):
                events = await self.stream(
                    "Android 2.0 的 Button 组件如何设置点击回调 XR8991？", "成功[资料1]"
                )
            first, retry = kb.await_args_list
            self.assertEqual(first.kwargs, retry.kwargs)
            self.assertEqual(
                retry.kwargs["scope"], dict(platform="android", version="2.0", component="button")
            )
            self.assertEqual(retry.kwargs["required_codes"], ["xr8991"])
            self.assertIn("事件绑定", retry.args[0])
            self.assertIn("XR8991", retry.args[0])
            self.assertEqual(next(e for e in events if e["type"] == "sources")["round"], 2)
            self.assertTrue(any(e.get("content") == "成功[资料1]" for e in events))

    async def test_empty_retry_respects_limits(self):
        for options in (
            dict(search_max_rounds=1),
            dict(max_tool_calls=1),
            dict(max_consecutive_empty=1),
            dict(query_rewrite=False),
        ):
            kb = AsyncMock(return_value={"kb_results": []})
            with patch.dict(TOOL_EXECUTORS, kb_search=kb), patch.multiple(settings, **options):
                events = await self.stream("请查知识库回答：如何设置点击回调？")
            kb.assert_awaited_once()
            self.assertEqual(events[-1]["stop"], "missing_evidence")
        for reason in ("unavailable", "timeout", "incomplete_comparison"):
            kb = AsyncMock(return_value={"error": reason})
            with patch.dict(TOOL_EXECUTORS, kb_search=kb):
                await self.stream("请查知识库回答：如何设置点击回调？")
            kb.assert_awaited_once()

    async def test_instruction_without_question(self):
        kb = AsyncMock()
        with patch.dict(TOOL_EXECUTORS, kb_search=kb):
            events = await self.stream("请根据知识库回答")
        kb.assert_not_awaited()
        self.assertEqual(events[-1]["stop"], "clarify")

    async def test_timeout(self):
        with patch.dict(TOOL_EXECUTORS, kb_search=AsyncMock(side_effect=TimeoutError)):
            events = await self.stream("请根据知识库回答：什么是 ReAct？")
        self.assertIn("timeout", [e.get("reason") for e in events])

    async def test_unavailable_without_explicit_policy(self):
        kb = AsyncMock(return_value={"error": "unavailable"})
        with patch.dict(TOOL_EXECUTORS, kb_search=kb):
            events = await self.stream("什么是 ReAct？", [call("kb_search", "ReAct")], "不可靠答案")
        self.assertEqual(
            next(e["stop"] for e in events if e["type"] == "result_check"), "kb_unavailable"
        )
        self.assertNotIn("不可靠答案", [e.get("content") for e in events])

    async def test_budget(self):
        kb = AsyncMock(return_value=dict(kb_results=[dict(id="a", text="evidence")]))
        with patch.dict(TOOL_EXECUTORS, kb_search=kb), patch.object(settings, "max_tool_calls", 1):
            events = await self.stream(
                "问题", [call("kb_search", "a"), call("kb_search", "b")], "ok"
            )
        self.assertEqual(kb.await_count, 1)
        self.assertEqual(events[-2]["stop"], "budget")

    async def test_followup(self):
        kb = AsyncMock(side_effect=[dict(kb_results=[dict(id=k, text=k)]) for k in "ab"])
        with (
            patch.dict(TOOL_EXECUTORS, kb_search=kb),
            patch.object(settings, "answer_mode", "strict"),
        ):
            events = await self.stream(
                "根据知识库比较 A 和 B",
                '{"status":"partial","query":"B"}',
                '{"status":"sufficient","coverage":[{"point":"A","sources":[1]},{"point":"B","sources":[2]}]}',
                "答案[资料1][资料2]",
                '{"complete":true,"checks":[{"id":1,"supported":true,"evidence":["1:1","2:1"]}]}',
            )
        self.assertEqual(kb.await_count, 2)
        self.assertEqual(events[-1]["usage"]["total_tokens"], 12)
        self.assertEqual(events[-2]["verification"], "passed")
        self.assertEqual(events[-2]["invalid"], [])

    async def test_no_progress(self):
        kb = AsyncMock(return_value=dict(kb_results=[dict(id="a", text="x")]))
        with patch.dict(TOOL_EXECUTORS, kb_search=kb):
            events = await self.stream(
                "问题",
                [call("kb_search", "A")],
                [call("kb_search", " a ")],
                [call("kb_search", "B")],
                "结束[资料1]",
            )
        self.assertEqual(kb.await_count, 2)
        self.assertEqual(events[-2]["stop"], "no_progress")
        self.assertEqual(sum(e["type"] == "sources" for e in events), 1)

    async def test_no_web_for_latest(self):
        events = await self.stream("不要联网，告诉我今天最新的新闻")
        self.assertEqual(events[-1]["stop"], "blocked")

    async def test_clarification(self):
        kb = AsyncMock(
            return_value=dict(kb_results=[dict(id="a", text="x", requires_assessment=True)])
        )
        with patch.dict(TOOL_EXECUTORS, kb_search=kb):
            events = await self.stream(
                "根据知识库比较A和B", '{"status":"clarify","missing":"平台版本"}'
            )
        self.assertEqual(events[-2]["stop"], "clarify")
        self.assertIn("平台版本", events[-3]["content"])

    async def test_incomplete_sse(self):
        transport = httpx.MockTransport(
            lambda req: httpx.Response(
                200, text='data: {"type":"token","content":"unfinished"}\n\n'
            )
        )
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            row = await evaluate(client, load_all_faqs()[0], "test")
        self.assertEqual(row["error"], "missing_done")
        self.assertEqual(summarize([row])["task_success"], 0)

    async def test_missing_key(self):
        record = load_all_faqs()[0]
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(settings, "data_dir", Path(directory)),
            patch.object(settings, "database_url", ""),
            patch.object(settings, "llm_api_key", ""),
            patch.object(settings, "retrieval_mode", "bm25"),
        ):
            async with (
                app.router.lifespan_context(app),
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://test"
                ) as client,
            ):
                await app.state.index_task
                row = await evaluate(client, record, "你好")
                self.assertEqual(row["error"], "missing_api_key")

    def test_provider_error_redaction(self):
        from app.api.routes_chat import _model_error

        exc = RuntimeError("private upstream response")
        exc.status_code = 401
        result = _model_error(exc, "图片解析")
        self.assertNotIn("private", str(result))
        self.assertEqual(result["code"], "authentication_failed")

    async def test_sse(self):
        record = load_all_faqs()[0]
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(settings, "data_dir", Path(directory)),
            patch.object(settings, "database_url", ""),
            patch.object(settings, "retrieval_mode", "bm25"),
            patch.object(settings, "evidence_check", False),
        ):
            (Path(directory) / "faqs.json").write_bytes(Path("data/faqs.json").read_bytes())
            async with app.router.lifespan_context(app):
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://test"
                ) as client:
                    await app.state.index_task
                    self.assertEqual((await client.get("/health/ready")).json()["faq_count"], 1293)
                    self.assertFalse(faq_index().search("zzznomatchingword？", 4))
                    with patch(
                        "app.agent.loop.get_llm_client",
                        return_value=Script("回答[资料1]", "回答[资料1]"),
                    ):
                        query = "根据知识库回答：" + record.question
                        row = await evaluate(
                            client,
                            record,
                            query,
                            AsyncMock(return_value=dict(correctness=1, completeness=1)),
                        )
                        self.assertTrue(row["success"], row)
                        failed = await evaluate(
                            client, record, query, AsyncMock(side_effect=ValueError)
                        )
                        self.assertIsNone(summarize([row, failed])["task_success"])
        faq_index.cache_clear()
