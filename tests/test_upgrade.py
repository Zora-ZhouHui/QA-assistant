import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from app.agent.loop import AgentService
from app.agent.policy import contextual_query
from app.agent.tools import TOOL_EXECUTORS
from app.agent.tools.kb_search import run_kb_search
from app.config import settings
from app.core.context import fit, estimate, ContextFull
from app.core.contracts import SessionMemory
from app.core.vectorstore import VectorStore
from app.services.embedding_snapshot import get_snapshot
from app.services.indexer import load_manifest, scan_knowledge_files, sync_index
from app.services.memory import MemoryService
from app.services.retrieval.dense import DenseRetriever
from app.services.retrieval.pipeline import HybridRetriever
from app.services.retrieval.sparse import BM25Index
from app.services.scope import constraints, Scope


class Upgrade(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.multiple(settings, data_dir=self.root, retrieval_mode="dense"))
        get_snapshot.cache_clear()
        self.addCleanup(get_snapshot.cache_clear)

    def test_scan(self):
        for file in (
            "sessions/x/summary.md",
            "vision_cache/img.txt",
            "embedding_model.txt",
            "knowledge/a.md",
            "d2l/ok.html",
        ):
            path = self.root / file
            path.parent.mkdir(exist_ok=True, parents=True)
            path.touch()
        (self.root / "knowledge/link.md").symlink_to(self.root / "sessions/x/summary.md")
        self.assertEqual({p.name for p in scan_knowledge_files()}, {"a.md", "ok.html"})

    async def test_compress(self):
        memory = MemoryService()
        sid = "abc12345"
        self.enterContext(patch.object(settings, "database_url", ""))
        settings.sessions_dir.mkdir()
        await memory.open()
        self.addAsyncCleanup(memory.engine.dispose)

        async def append(values):
            rows = [
                dict(role=role, content=text) for role, text in zip(["user", "assistant"], values)
            ]
            async with memory.engine.begin() as c:
                await memory.append_rows(c, sid, rows, rows)

        await append(["old" * 10, "answer" * 10])
        await append(["recent", "reply"])

        async def ongoing(*args):
            await append(["new", "reply"])
            return "summary"

        with (
            patch.multiple(settings, memory_window_tokens=2, memory_target_tokens=1),
            patch.object(memory, "_compress_llm", ongoing),
        ):
            await memory.maybe_compress(sid)
        self.assertEqual(
            (await memory.load(sid)).messages[-2:], (await memory.load_archive(sid))[-2:]
        )
        self.assertEqual(len((await memory.load(sid)).messages), 4)

    def test_failures(self):
        store = Mock()
        store.query.side_effect = RuntimeError()
        store.query_faq.return_value = [dict(text="a")]
        with self.assertLogs(level="ERROR"):
            self.assertEqual(
                DenseRetriever(store).retrieve([], 1)[0]["unavailable_collections"], ["docs"]
            )
            store.query_faq.return_value = []
            with self.assertRaises(RuntimeError):
                DenseRetriever(store).retrieve([], 1)

    def test_chroma_update_and_scope(self):
        store = VectorStore()
        embed = Mock()
        embed.embed_documents.side_effect = lambda chunks: [[1.0, 0.0] for _ in chunks]
        embed.embed_query.return_value = [1.0, 0.0]
        for module in (
            "app.services.indexer",
            "app.services.rag",
            "app.services.retrieval.pipeline",
        ):
            self.enterContext(patch(module + ".get_vector_store", return_value=store))
        for module in ("app.services.rag", "app.services.retrieval.pipeline"):
            self.enterContext(patch(module + ".get_embedder", return_value=embed))
        self.enterContext(
            patch("app.services.retrieval.pipeline.get_bm25_index", return_value=BM25Index())
        )
        for platform in ("ios", "android"):
            path = self.root / f"knowledge/platform={platform}/version=v2/component=Button/help.md"
            path.parent.mkdir(parents=True)
            path.write_text("Button " + platform)
        self.assertEqual(sync_index()["indexed"], 2)
        old = store.document_ids()
        path.write_text("")
        self.assertEqual(sync_index()["failed"], 1)
        self.assertEqual(store.document_ids(), old)
        path.write_text("Button updated android")
        self.assertEqual(sync_index()["updated"], 1)
        self.assertEqual(store.count(), 2)
        self.assertEqual(len(load_manifest().list_all()), 2)
        pipe = HybridRetriever()
        for mode in ("dense", "hybrid", "rrf"):
            rows = pipe.retrieve(
                "Button",
                4,
                mode=mode,
                scope=Scope(platform="Android", version="2", component="button").tags(),
            )
            self.assertEqual([r["text"] for r in rows], ["Button updated android"])
            self.assertEqual(pipe.retrieve("x", 2, scope={"platform": "web"}), [])

    def test_rewrite(self):
        mem = SessionMemory(
            [dict(role="user", content=t) for t in ("old", "ReAct 的限制", "那它的优点呢")]
        )
        q = contextual_query("请根据知识库回答：这个如何使用", mem)
        self.assertIn("ReAct", q)
        self.assertNotIn("old", q)
        self.assertEqual(contextual_query("MCP 是什么", mem), "MCP 是什么")
        self.assertEqual(
            constraints("平台：Android 版本：v2.0"), dict(platform="android", version="2.0")
        )
        with self.assertRaises(ValueError):
            constraints("平台：Android", dict(platform="ios"))

    def test_budget(self):
        messages = [
            dict(role="system", content="system"),
            dict(role="user", content="old" * 2000),
            dict(role="assistant", content="ok"),
            dict(role="user", content="now"),
            dict(role="assistant", content=None, tool_calls=[{"id": "1"}]),
            dict(role="tool", tool_call_id="1", content="据" * 1000),
        ]
        with patch.multiple(settings, context_tokens=1400, output_tokens=300):
            out = fit(messages)
            self.assertLessEqual(estimate(out), 1100)
            self.assertEqual(out[-1]["tool_call_id"], "1")
            self.assertEqual(out[1]["content"], "now")
            self.assertEqual(len(messages[-1]["content"]), 1000)
            with self.assertRaises(ContextFull):
                fit(messages[:2])

    async def test_low_score(self):
        mock = AsyncMock(return_value=[dict(cosine=0.1, score=0.99)])
        with patch("app.agent.tools.kb_search.get_rag_service", return_value=Mock(search=mock)):
            result = await run_kb_search(json.dumps({"query": "unknown"}))
            self.assertEqual(result["error"], "low_relevance")

    async def test_single(self):
        calls = []

        async def generate(messages, tools):
            calls.append(tools)
            yield dict(type="token", content="[资料1]")

        kb = AsyncMock(return_value={"kb_results": [dict(id="a", text="x")]})
        with (
            patch.dict(TOOL_EXECUTORS, kb_search=kb),
            patch(
                "app.agent.loop.get_llm_client", return_value=Mock(stream_chat_with_tools=generate)
            ),
        ):
            events = [e async for e in AgentService().run_stream("比较A和B", baseline=True)]
        self.assertEqual(calls, [None])
        self.assertEqual(kb.await_count, 1)
        self.assertEqual(events[-1]["cited"], [1])

    async def test_conflict_stops(self):
        async def generate(messages, tools):
            yield dict(type="token", content='{"status":"conflicting","missing":"版本"}')

        kb = AsyncMock(return_value={"kb_results": [dict(id="a", text="x")]})
        with (
            patch.dict(TOOL_EXECUTORS, kb_search=kb),
            patch(
                "app.agent.loop.get_llm_client", return_value=Mock(stream_chat_with_tools=generate)
            ),
        ):
            events = [e async for e in AgentService().run_stream("根据知识库比较A和B")]
        self.assertEqual(events[-1]["stop"], "conflicting")
        self.assertEqual(events[-1]["llm_calls"], 1)

    async def test_exact_code(self):
        mock = AsyncMock(return_value=[dict(score=0.99, text="配置 XR89901")])
        with patch("app.agent.tools.kb_search.get_rag_service", return_value=Mock(search=mock)):
            self.assertEqual((await run_kb_search('{"query":"XR8990"}'))["error"], "low_relevance")
            self.assertEqual(len((await run_kb_search('{"query":"xr89901"}'))["kb_results"]), 1)

    async def test_scope_never_widens(self):
        kb = AsyncMock(return_value={})
        with patch.dict(TOOL_EXECUTORS, kb_search=kb):
            events = [e async for e in AgentService().run_stream("组件：Button 平台：Android")]
        self.assertEqual(
            kb.await_args.kwargs["scope"], {"component": "button", "platform": "android"}
        )
        self.assertFalse(events[0]["web"])
        self.assertEqual(events[-1]["stop"], "missing_evidence")

    async def test_multiple_versions_need_clarification(self):
        docs = [
            dict(
                collection="docs",
                source=f"knowledge/component=btn/version={i}/a.md",
                text="spec",
                id=str(i),
            )
            for i in (1, 2)
        ]
        kb = AsyncMock(return_value={"kb_results": docs})
        with patch.dict(TOOL_EXECUTORS, kb_search=kb):
            events = [e async for e in AgentService().run_stream("根据知识库回答：btn 的默认值")]
        self.assertEqual(events[-1]["stop"], "clarify")
        self.assertEqual(events[-1]["llm_calls"], 0)
