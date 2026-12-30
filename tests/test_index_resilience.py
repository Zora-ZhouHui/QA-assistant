"""Regression checks for online index availability, fallback and recovery."""

import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import httpx

from app.agent import dispatch, flow
from app.agent.state import AgentState
from app.config import settings
from app.main import app
from app.services.json_file import write_json
from app.services.rag import get_rag_service
from app.services.retrieval.pipeline import HybridRetriever, confident


class Startup(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(
            patch.multiple(
                settings,
                data_dir=root,
                database_url="",
                retrieval_mode="dense",
                agent_policy=True,
            )
        )
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local")
        )

    async def test_health_while_building(self):
        finish = asyncio.Event()

        async def build(status):
            await finish.wait()
            status.update(ready=True)

        with patch("app.main.sync_knowledge", side_effect=build):
            async with app.router.lifespan_context(app):
                try:
                    self.assertEqual((await self.client.get("/health/live")).status_code, 200)
                    ready = await self.client.get("/health/ready")
                    self.assertEqual(ready.status_code, 503)
                    self.assertEqual(ready.json()["phase"], "building")
                    r = await self.client.post(
                        "/api/chat", json=dict(session_id="session01", question="hello")
                    )
                    self.assertEqual(r.status_code, 503)
                    self.assertNotIn("X-Run-ID", r.headers)
                finally:
                    finish.set()
                    await app.state.index_task
                self.assertEqual((await self.client.get("/health/ready")).status_code, 200)

    async def test_corrupt_manifest_still_serves_health_and_history(self):
        settings.manifest_file.write_text("{private")
        with self.assertLogs("app.main", level="ERROR"):
            async with app.router.lifespan_context(app):
                await app.state.index_task
                ready = await self.client.get("/health/ready")
                self.assertEqual(ready.status_code, 503)
                self.assertEqual(ready.json()["phase"], "failed")
                self.assertNotIn("private", ready.text)
                self.assertEqual((await self.client.get("/api/sessions")).status_code, 200)
                self.assertEqual((await self.client.get("/api/documents")).status_code, 503)
                with self.assertRaisesRegex(RuntimeError, "知识库"):
                    await get_rag_service().search("q", 1)

    async def test_atomic_json_preserves_old_file_on_failure(self):
        path = settings.manifest_file
        path.write_text("{}")
        with self.assertRaises(TypeError):
            write_json(path, {"invalid": object()})
        self.assertEqual(path.read_text(), "{}")
        self.assertEqual(list(path.parent.iterdir()), [path])


class Retrieval(unittest.TestCase):
    def setUp(self):
        self.r = HybridRetriever()
        self.r._store = Mock()
        self.r._store.query_all.side_effect = lambda *args: [
            dict(id="dense", collection="faq", text="kept", score=0.81)
        ]
        self.r._store.iter_all.return_value = [dict(text="example")]
        self.r._embedder = Mock()
        self.r._embedder.embed_query.return_value = [1.0]
        self.r._sparse = Mock()
        self.r._sparse.is_built.return_value = False
        self.r._sparse.build.return_value = False
        self.enterContext(patch.multiple(settings, sparse_retry_seconds=30, rerank_enabled=False))

    def search(self, mode, **options):
        return self.r.retrieve("q", 2, collections=("faq",), mode=mode, **options)

    def test_cooldown_and_retry(self):
        with patch("app.services.retrieval.pipeline.time.monotonic", return_value=10) as now:
            for _ in range(3):
                self.assertEqual(self.search("hybrid")[0]["id"], "dense")
                with self.assertRaisesRegex(RuntimeError, "RRF"):
                    self.search("rrf")
            self.assertEqual(self.r._store.iter_all.call_count, 1)
            now.return_value = 41
            self.assertFalse(self.r.ensure_sparse())
            self.assertEqual(self.r._store.iter_all.call_count, 2)
            self.r._sparse.build.return_value = True
            self.assertTrue(self.r.ensure_sparse(refresh=True))
            self.assertEqual(self.r._store.iter_all.call_count, 3)

    def test_index_read_exception_also_backs_off(self):
        self.r._store.iter_all.side_effect = RuntimeError("simulated")
        self.r._sparse.is_built.return_value = True
        with self.assertLogs("app.retrieval", level="ERROR"):
            self.assertFalse(self.r.ensure_sparse(refresh=True))
            self.assertEqual(self.search("hybrid")[0]["id"], "dense")
            self.assertFalse(self.r.ensure_sparse())
        self.r._store.iter_all.assert_called_once()
        self.r._sparse.search.assert_not_called()

    def test_keep_valid_candidates_when_vector_disappears(self):
        self.r._sparse.is_built.return_value = True
        self.r._sparse.search.side_effect = lambda *args: [
            dict(collection="faq", id="stale"),
            dict(collection="faq", id="valid"),
        ]
        self.r._store.stored_embeddings.return_value = {"valid": [0.7]}
        for mode in ("hybrid", "rrf"):
            with self.subTest(mode=mode), self.assertLogs("app.retrieval", level="WARNING"):
                self.assertEqual([r["id"] for r in self.search(mode)], ["dense", "valid"])
            with self.assertRaisesRegex(RuntimeError, "不一致"):
                self.search(mode, strict=True)

    def test_explicit_rerank_switch_does_not_enable_strict_mode(self):
        self.r._store.query_all.side_effect = None
        self.r._store.query_all.return_value = [
            dict(id="one", score=0.5, collection="faq", unavailable_collections=["docs"])
        ]
        self.assertFalse(confident(self.search("dense", use_rerank=False)))
        with self.assertRaisesRegex(RuntimeError, "集合不可用"):
            self.search("dense", use_rerank=False, strict=True)


class Assessment(unittest.IsolatedAsyncioTestCase):
    async def test_mixed_subquery_bands_are_order_independent(self):
        runtime = SimpleNamespace(stream_writer=lambda _: None, context=SimpleNamespace(llm=Mock()))
        docs = [dict(id="d", collection="docs", text="doc", score=0.85)]
        faq = [
            dict(id=str(i), collection="faq", text="faq", score=v) for i, v in enumerate([0.9, 0.7])
        ]
        self.enterContext(
            patch.multiple(
                settings,
                semantic_routing=True,
                agent_policy=True,
                evidence_check=True,
                retrieval_mode="dense",
                embedding_model="BAAI/bge-small-zh-v1.5",
                rerank_enabled=False,
            )
        )
        for probe in (False, True):
            for left, right in ((docs, faq), (faq, docs)):
                state = dict(
                    agent=AgentState().snapshot(),
                    messages=[dict(content="") for _ in range(3)],
                    lookups=[],
                    strict=False,
                    probe=probe,
                    required=[],
                    scene="",
                    round_no=1,
                    verification="skipped",
                    scope={},
                    insufficient=False,
                    query="q",
                    calls=0,
                    usage={},
                    jobs=[dict(slot=i, name="kb_search", query=str(i)) for i in (1, 2)],
                    results=[
                        dict(slot=i, result=dict(kb_results=rows), elapsed=0)
                        for i, rows in [(2, right), (1, left)]
                    ],
                )
                state.update(await dispatch.merge(state, runtime))
                expected = "uncalibrated_probe" if probe else "uncalibrated"
                self.assertEqual(state["confidence"], expected)
                verdict = SimpleNamespace(status="sufficient", missing="", query="", coverage=[])
                with patch.object(flow, "assess", AsyncMock(return_value=verdict)) as judge:
                    await flow.evidence(state, runtime)
                    self.assertEqual(judge.await_count, int(probe))
