import asyncio
import json
import os
import tempfile
import threading
import unittest
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
from test_reliability import Script, call

from app.agent.loop import AgentService
from app.agent.tools import TOOL_EXECUTORS
from app.api.routes_chat import ChatRequest, generate
from app.config import settings
from app.core.capacity import retrieve_cpu
from app.main import app
from app.services.memory import get_memory_service
from app.services.retrieval.pipeline import confident
from app.services.runtime import manager


def parse(response):
    return [json.loads(l[5:]) for l in response.text.splitlines() if l.startswith("data:")]


class Storage(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for k, v in dict(
            data_dir=Path(tmp.name),
            database_url=os.getenv("ROMA_TEST_DB", ""),
            retrieval_mode="bm25",
            evidence_check=False,
        ).items():
            self.enterContext(patch.object(settings, k, v))
        self.sid = uuid.uuid4().hex
        self.req = ChatRequest(session_id=self.sid, question="hello", request_id=uuid.uuid4().hex)
        d = settings.sessions_dir / self.sid
        d.mkdir(parents=True)
        (d / "messages.jsonl").write_text('{"role":"user","content":"legacy"}')
        self.mem = get_memory_service()
        await self.mem.open()
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local")
        )

    async def asyncTearDown(self):
        await manager.close()
        await self.mem.delete_session(self.sid)
        await self.mem.engine.dispose()

    async def test_migration_and_delete(self):
        self.assertEqual((await self.mem.load(self.sid)).messages[0]["content"], "legacy")
        await self.mem.delete_session(self.sid)
        await self.mem.engine.dispose()
        await self.mem.open()
        self.assertEqual(await self.mem.load_archive(self.sid), [])

    async def test_summary_race(self):
        async def add(n):
            rows = [dict(role="user", content=str(i)) for i in n]
            async with self.mem.engine.begin() as c:
                await self.mem.append_rows(c, self.sid, rows, rows)

        await add(range(6))
        started = asyncio.Event()
        release = asyncio.Event()

        async def compress(*_):
            started.set()
            await release.wait()
            return "summary"

        with (
            patch.object(settings, "memory_window_tokens", 1),
            patch.object(settings, "memory_target_tokens", 1),
            patch.object(self.mem, "_compress_llm", compress),
        ):
            task = asyncio.create_task(self.mem.maybe_compress(self.sid))
            await asyncio.wait_for(started.wait(), 3)
            await add([99])
            release.set()
            await task
        m = await self.mem.load(self.sid)
        self.assertEqual(m.messages[-1]["content"], "99")
        self.assertEqual(m.running_summary, "summary")
        self.assertEqual(len(await self.mem.load_archive(self.sid)), 8)

    async def test_conflict_idempotency_cancel(self):
        entered = asyncio.Event()

        async def slow(req, run):
            entered.set()
            await asyncio.sleep(10)
            yield {"type": "done"}

        stream = await manager.start(self.req, slow)
        rid = stream.headers["X-Run-ID"]
        await asyncio.wait_for(entered.wait(), 3)
        dup = await manager.start(self.req, slow)
        self.assertEqual(dup.headers["X-Run-ID"], rid)
        for change in [dict(question="other"), dict(request_id=None)]:
            response = await self.client.post("/api/chat", json={**self.req.model_dump(), **change})
            self.assertEqual(response.status_code, 409)
        with patch.object(settings, "max_runs", 1):
            self.assertEqual(
                (
                    await self.client.post(
                        "/api/chat", json=dict(session_id="aaaaaaaa", question="q")
                    )
                ).status_code,
                429,
            )
        cancelled = await self.client.post(f"/api/runs/{rid}/cancel")
        self.assertEqual(cancelled.json()["status"], "cancelled")
        self.assertEqual(len(await self.mem.load_archive(self.sid)), 1)

    async def test_checkpoint_restart(self):
        kb = AsyncMock(return_value=dict(kb_results=[dict(id="one", collection="faq", text="doc")]))
        payload = {**self.req.model_dump(), "question": "请根据知识库回答：test"}
        with patch.dict(TOOL_EXECUTORS, kb_search=kb):
            with patch("app.agent.loop.get_llm_client", return_value=Script()):
                r = await self.client.post("/api/chat", json=payload)
            rid = r.headers["X-Run-ID"]
            self.assertEqual(parse(r)[-1]["type"], "error")
            await self.mem.engine.dispose()
            await self.mem.open()
            with patch("app.agent.loop.get_llm_client", return_value=Script("answer[资料1]")):
                r = await self.client.post(f"/api/runs/{rid}/resume")
                self.assertEqual(parse(r)[-1]["type"], "done", r.text)
            kb.assert_awaited_once()
            again = await self.client.post("/api/chat", json=payload)
            self.assertEqual(again.headers["X-Run-ID"], rid)
            self.assertNotIn("error", [e["type"] for e in parse(again)])
            self.assertEqual(len(await self.mem.load_archive(self.sid)), 3)
            cursor = parse(r)[0]["seq"]
            part = await self.client.get(f"/api/runs/{rid}/events?after={cursor}")
            self.assertEqual(parse(part), parse(r)[1:])

    async def test_parallel(self):
        together = asyncio.Event()
        starts = []

        async def kb(args, **kwargs):
            q = json.loads(args)["query"]
            starts.append(q)
            if len(starts) == 2:
                together.set()
            await asyncio.wait_for(together.wait(), 1)
            if q == "a":
                await asyncio.sleep(0.04)
            return dict(kb_results=[dict(id=q, collection="faq", text=q)])

        calls = [call("kb_search", q) for q in ("a", "b", "a")]
        with (
            patch.dict(TOOL_EXECUTORS, kb_search=kb),
            patch("app.agent.loop.get_llm_client", return_value=Script(calls, "ok")),
        ):
            rows = [e async for e in AgentService().run_stream("test")]
        self.assertEqual(len(starts), 2)
        self.assertEqual(
            [e["documents"][0]["id"] for e in rows if e["type"] == "sources"], ["a", "b"]
        )

    async def test_thread_gate(self):
        event = threading.Event()
        with patch.object(settings, "retrieval_limit", 1):
            task = asyncio.create_task(retrieve_cpu(event.wait, 2))
            await asyncio.sleep(0.03)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            second = asyncio.create_task(retrieve_cpu(lambda: 1))
            await asyncio.sleep(0.04)
            self.assertFalse(second.done())
            event.set()
            self.assertEqual(await second, 1)

    def test_confidence(self):
        self.assertTrue(confident([{"score": 0.97}, {"score": 0.7}]))
        self.assertFalse(confident([{"score": 0.88}, {"score": 0.86}]))

    async def test_partial_batch_resume(self):
        seen = []

        async def kb(args, **kwargs):
            q = json.loads(args)["query"]
            seen.append(q)
            if q == "slow" and seen.count(q) == 1:
                await asyncio.sleep(60)
            return dict(kb_results=[dict(id=q, collection="faq", text=q)])

        with (
            patch.dict(TOOL_EXECUTORS, kb_search=kb),
            patch(
                "app.agent.loop.get_llm_client",
                return_value=Script(
                    [call("kb_search", "fast"), call("kb_search", "slow")], "ok[资料1]"
                ),
            ),
        ):
            stream = await manager.start(self.req, generate)
            rid = stream.headers["X-Run-ID"]
            async with asyncio.timeout(5):
                while True:
                    snapshot = json.loads((await manager.lookup(rid))["checkpoint"])
                    results = snapshot.get("agent", {}).get("results")
                    if results and results[0]:
                        break
                    await asyncio.sleep(0.02)
            await manager.close()
            self.assertEqual((await manager.lookup(rid))["status"], "interrupted")
            await self.mem.engine.dispose()
            await self.mem.open()
            resumed = await self.client.post(f"/api/runs/{rid}/resume")
            self.assertEqual(parse(resumed)[-1]["type"], "done", resumed.text)
            self.assertEqual(seen, ["fast", "slow", "slow"])
            sources = [e["documents"][0]["index"] for e in parse(resumed) if e["type"] == "sources"]
            self.assertEqual(sources, [1, 2])

    async def test_images_do_not_enter_context(self):
        archive = [dict(role="user", content="图片", images=["data:image/png;base64,AA"])]
        ctx = [dict(role="user", content="ocr")]
        async with self.mem.engine.begin() as c:
            await self.mem.append_rows(c, self.sid, archive, ctx)
        self.assertEqual(await self.mem.last_images(self.sid), archive[0]["images"])
        self.assertEqual((await self.mem.load(self.sid)).messages[-1], ctx[0])

    async def test_stream_reconnect_while_running(self):
        ready = asyncio.Event()

        async def mock(req, run):
            yield dict(type="token", content="first")
            await ready.wait()
            data = [dict(role="assistant", content="first")]
            run.turn = data, data
            yield dict(type="done")

        response = await manager.start(self.req, mock)
        rid = response.headers["X-Run-ID"]
        it = response.body_iterator
        await anext(it)
        await it.aclose()
        ready.set()
        replay = await self.client.get(f"/api/runs/{rid}/events?after=1")
        self.assertEqual([x["type"] for x in parse(replay)], ["token", "done"])


class Ingestion(unittest.TestCase):
    def test_batch_retry_and_question_change(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        from app.eval.dataset import sample_faqs
        from app.services.embedding_snapshot import EmbeddingSnapshot
        from app.services.faq_indexer import sync_faq

        rows = [SimpleNamespace(**vars(r)) for r in sample_faqs(3)]
        store = Mock()
        ids = set()
        store.faq_ids.side_effect = lambda: ids.copy()

        def upsert(batch, vectors):
            ids.update(r.faq_id for r in batch)

        store.upsert_faq_batch.side_effect = upsert
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(settings, "data_dir", Path(d)),
            patch.object(settings, "faq_batch_size", 2),
            patch("app.services.faq_indexer.get_vector_store", return_value=store),
            patch("app.services.faq_indexer.get_embedder") as emb,
            patch("app.services.faq_indexer.load_faqs_by_source", return_value={"test": rows}),
            patch(
                "app.services.faq_indexer.get_snapshot",
                return_value=EmbeddingSnapshot(Path(d) / "input.json"),
            ),
        ):
            emb.return_value.embed_documents.side_effect = [
                RuntimeError("temporary"),
                [[0]],
                [[0], [1]],
                [[1]],
            ]
            with self.assertLogs("faq_indexer", level="ERROR"):
                self.assertEqual(sync_faq()["failed"], 2)
            self.assertEqual(sync_faq()["indexed"], 2)
            self.assertEqual(sync_faq()["skipped"], 3)
            rows[0].question += "?"
            self.assertEqual(sync_faq()["updated"], 1)

    def test_reuse_indexed_vectors(self):
        from unittest.mock import Mock

        from app.services.retrieval.pipeline import HybridRetriever

        retriever = HybridRetriever.__new__(HybridRetriever)
        retriever._store = Mock()
        retriever._store.stored_embeddings.return_value = {"a": [1.0, 0.0], "b": [0.0, 1.0]}
        items = [dict(collection="faq", id="a"), dict(collection="faq", id="b")]
        retriever._fill_cosine(items, [1.0, 0.0])
        self.assertEqual([x["score"] for x in items], [1.0, 0.0])
        retriever._store.stored_embeddings.assert_called_once_with("faq", ["a", "b"])
