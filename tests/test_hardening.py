import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from fastapi.testclient import TestClient
from filelock import FileLock, Timeout
from test_reliability import Script

from app.agent.loop import AgentService
from app.agent.policy import policy_for
from app.agent.routing import QuestionIndex
from app.agent.tools import TOOL_EXECUTORS
from app.config import settings
from app.core.vectorstore import VectorStore
from app.main import app
from app.services.faq_loader import CrawlFailure, load_faqs_by_source
from app.services.indexer import scan_knowledge_files
from app.services.retrieval.pipeline import reciprocal_rank_fusion
from app.services.vision import VisionParser


class Routing(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(settings, "agent_policy", True))
        self.enterContext(patch.object(settings, "web_search_allowed", True))

    def test_exact_overlap_and_negative_controls(self):
        index = QuestionIndex(["如何保障多个请求之间的会话隔离？（一面）"])
        self.assertEqual(index.match("如何保障多个请求之间的会话隔离"), "faq_exact")
        self.assertEqual(index.match("如何保障多个并发请求之间的会话隔离？"), "faq_overlap")
        self.assertEqual(index.match("如何设计 Agent 的记忆？"), "domain_question")
        for query in ["你好", "请翻译：如何设计 Agent 的记忆？", "请改写以下 RAG 方案", "2+2=?"]:
            self.assertIsNone(index.match(query), query)

    def test_source_permissions_override_routes(self):
        q = "如何设计 Agent 的记忆？"
        self.assertFalse(policy_for("不要用知识库，" + q, True, False).kb)
        self.assertFalse(policy_for("不要检索，" + q, True, False).web)
        self.assertFalse(policy_for("只查知识库，" + q, True, False).web)
        self.assertTrue(policy_for("只联网，不要联网", True, False).blocked)
        self.assertTrue(policy_for("最新版本是什么", False, False).blocked)
        only = policy_for("只联网，" + q, True, False)
        self.assertFalse(only.kb)
        self.assertEqual(only.required, ("web_search",))
        with patch.object(settings, "agent_policy", False):
            self.assertFalse(policy_for(q, True, False).required)
            self.assertFalse(policy_for("禁止联网", True, False).web)
        with patch.object(settings, "web_search_allowed", False):
            self.assertFalse(policy_for(q, True, False).web)
            self.assertTrue(policy_for("只联网", True, False).blocked)


class GraphChecks(unittest.IsolatedAsyncioTestCase):
    async def test_vision_order_and_literal_ocr(self):
        seen = []
        literal = "  <button>\n    # [资料1]\n"

        async def stream(messages, **kwargs):
            content = messages[0]["content"]
            seen.append([part["image_url"]["url"] for part in content[1:]])
            yield dict(type="token", content=literal)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(settings, "data_dir", Path(tmp)),
            patch.object(settings, "vision_model", "vision"),
            patch.object(settings, "vision_cache_enabled", True),
        ):
            parser = VisionParser()
            parser._llm = Mock(stream_chat_with_tools=stream)
            for scene, images in [
                ("ocr", ["a", "b"]),
                ("ocr", ["a", "b"]),
                ("design_compare", ["a", "b"]),
                ("design_compare", ["b", "a"]),
            ]:
                self.assertEqual([x async for x in parser.stream_parse(images, scene)], [literal])
            self.assertEqual(seen, [["a", "b"], ["a", "b"], ["b", "a"]])

    async def test_no_model_bypass_on_empty_auto_search(self):
        kb = AsyncMock(return_value={"kb_results": []})
        with (
            patch.dict(TOOL_EXECUTORS, kb_search=kb),
            patch("app.agent.loop.get_llm_client", return_value=Script("guess")),
        ):
            events = [e async for e in AgentService().run_stream("如何设计 Agent 的记忆？")]
        self.assertEqual(kb.await_count, 2)
        self.assertNotEqual(kb.await_args_list[0].args, kb.await_args_list[1].args)
        self.assertEqual(events[-1]["llm_calls"], 0)
        self.assertEqual(events[-1]["stop"], "missing_evidence")

    async def test_bad_judge_on_required_source(self):
        kb = AsyncMock(
            return_value={"kb_results": [dict(id="id", text="evidence", requires_assessment=True)]}
        )
        with (
            patch.dict(TOOL_EXECUTORS, kb_search=kb),
            patch("app.agent.loop.get_llm_client", return_value=Script("invalid", "guess")),
            patch.object(settings, "evidence_check", True),
        ):
            events = [e async for e in AgentService().run_stream("只查知识库，比较 A 和 B")]
        self.assertIn("check_failed", [e.get("stop") for e in events])
        self.assertNotIn("guess", [e.get("content") for e in events])

    async def test_vision_cache_is_scoped_and_optional(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(settings, "data_dir", Path(tmp)),
            patch.object(settings, "vision_model", "vision"),
            patch.object(settings, "vision_cache_enabled", True),
        ):
            parser = VisionParser()

            async def stream(*args, **kwargs):
                yield dict(type="token", content="ok")

            parser._llm = Mock(stream_chat_with_tools=stream)
            for cached in (False, True):
                self.assertEqual(
                    [x async for x in parser.stream_parse(["image"], "ocr")], ["ok"]
                )
                self.assertEqual(parser.cache_hit, cached)
            with patch("app.services.vision._publish", side_effect=OSError):
                self.assertEqual([x async for x in parser.stream_lookup(["image"], "line")], ["ok"])
                self.assertFalse(parser.cache_hit)


class StorageSafety(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(settings, "data_dir", self.tmp))

    def test_second_worker_stops_before_recovery(self):
        with (
            patch.object(settings, "database_url", ""),
            FileLock(self.tmp / "roma.db.lock"),
            patch("app.services.memory.MemoryService.open") as opened,
        ):
            with self.assertRaises(Timeout), TestClient(app):
                pass
            opened.assert_not_called()

    def test_bad_faq_source_never_becomes_deletion(self):
        row = dict(source="a", faq_id="a1", question="q", answer="a", source_url="")
        for records in [
            [],
            [row, {}],
            [row, row],
            [dict(row, source="b")],
            [dict(row, answer=" ")],
        ]:
            settings.faqs_file.write_text(json.dumps(dict(a=records)))
            self.assertIsInstance(load_faqs_by_source()["a"], CrawlFailure)
        settings.faqs_file.write_text(json.dumps(dict(a=[row], b=[dict(row, source="b")])))
        self.assertTrue(all(isinstance(x, CrawlFailure) for x in load_faqs_by_source().values()))

    def test_runtime_files_excluded(self):
        doc = self.tmp / "knowledge/public.md"
        doc.parent.mkdir()
        doc.write_text("doc")
        for d in (settings.sessions_dir, settings.vision_cache_dir, self.tmp / "eval_runs"):
            d.mkdir()
            (d / "secret.txt").write_text("private")
        (self.tmp / "link.txt").symlink_to(settings.vision_cache_dir / "secret.txt")
        self.assertEqual(scan_knowledge_files(), [doc])

    def test_document_failure_and_shorter_update(self):
        store = VectorStore()
        col = Mock()
        store._collections[store.DOCS_COLLECTION] = col
        col.get.return_value = {"ids": ["a:0", "a:1"]}
        col.upsert.side_effect = RuntimeError
        with self.assertRaises(RuntimeError):
            store.upsert_document("a", ["new"], [[1.0]], "source")
        col.delete.assert_not_called()
        col.upsert.side_effect = None
        store.upsert_document("a", ["new"], [[1.0]], "source")
        col.delete.assert_called_once_with(ids=["a:1"])

    def test_unique_across_collections(self):
        rows = reciprocal_rank_fusion(
            [dict(id="same", collection="docs")], [dict(id="same", collection="faq")]
        )
        self.assertEqual(len(rows), 2)


class ModelStream(unittest.IsolatedAsyncioTestCase):
    async def test_incomplete_model_output_never_finishes(self):
        from types import SimpleNamespace

        from app.core.llm import LLMClient

        class Stream:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

            async def __aiter__(self):
                yield SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            finish_reason=reason,
                            delta=SimpleNamespace(content="partial", tool_calls=[]),
                        )
                    ]
                )

        client = LLMClient()
        with patch.object(client, "_ensure_client") as provider:
            provider.return_value.chat.completions.create = AsyncMock(return_value=Stream())
            for reason in (None, "length", "content_filter"):
                with self.assertRaises(RuntimeError):
                    _ = [e async for e in client.stream_chat_with_tools([])]
