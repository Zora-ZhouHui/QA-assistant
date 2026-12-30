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
from sqlalchemy import select
from test_reliability import Script, call

from app.agent.loop import AgentService
from app.agent.tools import TOOL_EXECUTORS
from app.api.routes_chat import ChatRequest, generate
from app.config import settings
from app.core.capacity import retrieve_cpu
from app.main import app
from app.services.graph_store import checkpoints, graph_writes
from app.services.memory import get_memory_service
from app.services.retrieval.pipeline import confident
from app.services.runtime import manager

PNG = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="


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

        async def dispose_engine():
            await self.mem.engine.dispose()

        self.addAsyncCleanup(dispose_engine)
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local")
        )

    async def asyncTearDown(self):
        await manager.close()
        await self.mem.delete_session(self.sid)

    async def test_restart_commits_one_interruption(self):
        from app.services.database import events, initialize, runs, stamp

        rid = uuid.uuid4().hex
        async with self.mem.engine.begin() as c:
            await c.execute(
                runs.insert().values(
                    rid=rid,
                    request_id=rid,
                    sid=self.sid,
                    created=stamp(),
                    status="running",
                    seq=1,
                    input_json="{}",
                    checkpoint=json.dumps({"config": settings.execution_config()}),
                )
            )
            await c.execute(
                events.insert().values(
                    rid=rid,
                    sid=self.sid,
                    seq=1,
                    kind="run",
                    payload='{"type":"run","seq":1}',
                )
            )
        await initialize(self.mem.engine)
        await initialize(self.mem.engine)
        self.assertEqual((await manager.lookup(rid))["seq"], 2)
        replay = await self.client.get(f"/api/runs/{rid}/events?after=1")
        self.assertIn("id: 2\n", replay.text)
        self.assertEqual(parse(replay)[0]["code"], "interrupted")
        self.assertTrue(parse(replay)[0]["resumable"])
        self.assertEqual(await self.mem.load_trace(self.sid), parse(replay))
        self.assertEqual((await self.client.get(f"/api/runs/{rid}/events?after=2")).text, "")

    async def test_stale_reservation_after_crash(self):
        from app.services.database import initialize, runs, stamp

        with patch.object(settings, "run_output_tokens", 50):
            rid = uuid.uuid4().hex
            state = dict(
                config=settings.execution_config(),
                budget=dict(calls=1, output=0, cost="0", unknown=False, inflight=1),
            )
            async with self.mem.engine.begin() as c:
                await c.execute(
                    runs.insert().values(
                        rid=rid,
                        request_id=self.req.request_id,
                        sid=self.sid,
                        created=stamp(),
                        status="running",
                        input_json=self.req.model_dump_json(exclude={"request_id"}),
                        checkpoint=json.dumps(state),
                        seq=0,
                    )
                )
            await initialize(self.mem.engine)
            events = parse(await self.client.get(f"/api/runs/{rid}/events"))
            self.assertFalse(events[0]["resumable"])
            self.assertIn("尚未确认", events[0]["message"])
            self.assertEqual((await self.client.post(f"/api/runs/{rid}/resume")).status_code, 409)
            self.assertEqual((await manager.lookup(rid))["seq"], 1)

    async def test_resume_without_creation_time(self):
        from app.services.database import runs

        with patch("app.agent.loop.get_llm_client", return_value=Script()):
            resp = await self.client.post("/api/chat", json=self.req.model_dump())
        rid = resp.headers["X-Run-ID"]
        async with self.mem.engine.begin() as c:
            await c.execute(runs.update().where(runs.c.rid == rid).values(created=None))
        retry = await self.client.post(f"/api/runs/{rid}/resume")
        self.assertEqual(retry.status_code, 409)
        self.assertIn("缺少任务创建时间", retry.json()["detail"])

    async def test_unconfirmed_budget_does_not_loop(self):
        from app.core.budget import current_budget

        class LostUsage:
            async def stream_chat_with_tools(self, messages, tools):
                budget = current_budget.get()
                await budget.reserve("mock")
                await budget.settle("mock", None)
                yield dict(type="token", content="partial")
                raise RuntimeError("lost usage")

        with (
            patch.object(settings, "run_output_tokens", 100),
            patch("app.agent.loop.get_llm_client", return_value=LostUsage()),
        ):
            r = await self.client.post("/api/chat", json=self.req.model_dump())
            rid = r.headers["X-Run-ID"]
            event = parse(r)[-1]
            self.assertEqual(event["code"], "budget_unconfirmed")
            self.assertFalse(event["resumable"])
            self.assertEqual(event["budget"]["calls"], 1)
            self.assertEqual((await self.client.post(f"/api/runs/{rid}/resume")).status_code, 409)
            self.assertEqual((await manager.lookup(rid))["seq"], event["seq"])

    async def test_expired_sources_are_terminal(self):
        kb = AsyncMock(
            return_value=dict(
                kb_results=[dict(id="doc", collection="docs", text="example", doc_id="old")]
            )
        )
        self.req.question = "只查知识库，如何绑定事件？"
        with (
            patch.dict(TOOL_EXECUTORS, kb_search=kb),
            patch("app.agent.loop.get_llm_client", return_value=Script()),
        ):
            r = await self.client.post("/api/chat", json=self.req.model_dump())
            self.assertIn("sources", [e["type"] for e in parse(r)])
            rid = r.headers["X-Run-ID"]
            url = f"/api/runs/{rid}/resume"
            settings.manifest_file.write_text("{invalid")
            r = await self.client.post(url)
            self.assertEqual(parse(r)[-1]["code"], "publication_unavailable")
            self.assertTrue(parse(r)[-1]["resumable"])
            settings.manifest_file.write_text("{}")
            r = await self.client.post(url)
            self.assertEqual(parse(r)[-1]["code"], "document_expired")
            self.assertFalse(parse(r)[-1]["resumable"])
            self.assertEqual((await self.client.post(url)).status_code, 409)

    async def test_incomplete_graph_reports_a_recoverable_business_error(self):
        async def incomplete(*args, **kwargs):
            yield "values", {"answer": "uncommitted"}

        with patch("app.agent.loop.build_graph") as graph:
            graph.return_value.astream = incomplete
            response = await self.client.post("/api/chat", json=self.req.model_dump())
        error = parse(response)[-1]
        self.assertEqual(error["code"], "graph_incomplete")
        self.assertTrue(error["resumable"])
        self.assertNotIn("uncommitted", response.text)

    async def test_resume_checks_reranker_and_pool(self):
        with patch("app.agent.loop.get_llm_client", return_value=Script()):
            r = await self.client.post("/api/chat", json=self.req.model_dump())
        rid = r.headers["X-Run-ID"]
        for key, value in [
            ("rerank_model", "changed"),
            ("retrieval_candidate_k", 71),
            ("rerank_min_gap", 0.37),
            ("rerank_max_length", 246),
        ]:
            with self.subTest(key=key), patch.object(settings, key, value):
                r = await self.client.post(f"/api/runs/{rid}/resume")
                self.assertEqual(r.status_code, 409)
        config = settings.execution_config()
        with patch.object(settings, "llm_api_key", "rotated"):
            self.assertEqual(config, settings.execution_config())

    async def test_summary_coalesces_turns_and_rechecks_cursor(self):
        entered, release = asyncio.Event(), asyncio.Event()
        requests = []

        async def slow(history, summary):
            requests.append(history[0]["content"])
            entered.set()
            await release.wait()
            return "updated"

        async def add(question):
            rows = [dict(role="user", content=question), dict(role="assistant", content="ok")]
            async with self.mem.engine.begin() as c:
                await self.mem.append_rows(c, self.sid, rows, rows)

        with (
            patch.object(settings, "memory_turns", 1),
            patch.object(self.mem, "_compress_llm", slow),
        ):
            await add("first")
            manager.schedule_summary(self.sid)
            await asyncio.wait_for(entered.wait(), 5)
            task = manager.summaries[self.sid]
            await add("second")
            manager.schedule_summary(self.sid)
            manager.schedule_summary(self.sid)
            self.assertIs(task, manager.summaries[self.sid])
            release.set()
            await asyncio.wait_for(task, 5)
        self.assertEqual(requests, ["legacy", "first"])
        self.assertNotIn(self.sid, manager.summaries)

    async def test_replay_compacts_only_adjacent_plain_deltas(self):
        async def stream(req, run):
            run.last = float("inf")  # Keep this batch together on slow CI machines.
            for kind, value in [
                ("token", "a"),
                ("token", "b"),
                ("vision_token", "c"),
                ("vision_token", "d"),
                ("token", "e"),
            ]:
                yield dict(type=kind, content=value)
            run.turn = ([dict(role="assistant", content="abe")],) * 2
            yield dict(type="done")

        response = await manager.start(self.req, stream)
        rid = response.headers["X-Run-ID"]
        frames = [line async for line in response.body_iterator]
        await manager.join_terminal(self.sid)
        replay = await self.client.get(f"/api/runs/{rid}/events")
        self.assertEqual(replay.text, "".join(frames))
        self.assertEqual([e["seq"] for e in parse(replay)], [1, 2, 3, 4, 5])
        self.assertEqual([e["content"] for e in parse(replay)[1:-1]], ["ab", "cd", "e"])
        rest = await self.client.get(f"/api/runs/{rid}/events?after=2")
        self.assertEqual(parse(rest), parse(replay)[2:])

    async def test_legacy_purge_is_opt_in_and_scoped(self):
        directory = settings.sessions_dir / self.sid
        extra = directory / "other.md"
        extra.write_text("untouched")
        with patch.object(settings, "purge_legacy_files", False):
            await manager.delete(self.sid)
        self.assertTrue((directory / "messages.jsonl").exists())
        with patch.object(settings, "purge_legacy_files", True):
            await manager.delete(self.sid)
        self.assertFalse((directory / "messages.jsonl").exists())
        self.assertEqual(extra.read_text(), "untouched")

    async def test_case_scope_before_recent_limit(self):
        from app.services.cases import recall
        from app.services.database import cases

        rows = [
            dict(
                rid=uuid.uuid4().hex,
                sid=self.sid,
                problem="Button issue",
                solution="done",
                scope=json.dumps({"platform": "ios" if i == 0 else "android"}),
                updated=i,
            )
            for i in range(501)
        ]
        async with self.mem.engine.begin() as c:
            await c.execute(cases.insert(), rows)
        hits = await recall("Button issue", {"platform": "ios"}, 3, set())
        self.assertEqual([hit["id"] for hit in hits], [rows[0]["rid"]])

    async def test_long_graph_path(self):
        rid = uuid.uuid4().hex
        path = "segment/" * 32
        async with self.mem.engine.begin() as c:
            await c.execute(
                graph_writes.insert().values(
                    rid=rid,
                    cid="c",
                    task="t",
                    idx=1,
                    path=path,
                )
            )
            self.assertEqual(
                await c.scalar(select(graph_writes.c.path).where(graph_writes.c.rid == rid)), path
            )
            await c.execute(graph_writes.delete().where(graph_writes.c.rid == rid))

    async def test_explicit_recall(self):
        other = uuid.uuid4().hex
        self.addAsyncCleanup(self.mem.delete_session, other)
        self.enterContext(patch.multiple(settings, answer_mode="fast", semantic_routing=False))
        self.enterContext(patch("app.agent.loop.get_llm_client", return_value=Script(*["ok"] * 6)))

        async def chat(sid, question):
            response = await self.client.post(
                "/api/chat", json=dict(session_id=sid, question=question)
            )
            events = parse(response)
            self.assertEqual(events[-1]["type"], "done", events)
            return response.headers["X-Run-ID"], [
                d for e in events if e["type"] == "sources" for d in e["documents"]
            ]

        rid, _ = await chat(self.sid, "请翻译 XR8991")
        url = f"/api/sessions/{self.sid}/cases/{rid}"
        case = dict(problem="XR8991 点击失效", solution="检查绑定")
        self.assertEqual(
            (await self.client.put(url.replace(self.sid, other), json=case)).status_code, 404
        )
        self.assertTrue((await self.client.put(url, json=case)).is_success)
        restored = (await self.client.get(f"/api/sessions/{self.sid}/messages")).json()
        self.assertEqual(restored["confirmed"], [rid])
        self.assertEqual(restored["messages"][-1]["run_id"], rid)
        _, hits = await chat(other, "查历史案例：XR8992 点击失效")
        self.assertFalse(hits)
        _, hits = await chat(other, "查会话历史：XR8991")
        self.assertFalse(hits)
        _, hits = await chat(self.sid, "查会话历史：XR8991")
        self.assertIn("请翻译", hits[0]["text"])
        _, hits = await chat(other, "查历史案例：XR8991 点击失效")
        self.assertIn("检查绑定", hits[0]["text"])
        self.assertTrue((await self.client.delete(url)).is_success)
        _, hits = await chat(other, "查历史案例：XR8991 点击失效")
        self.assertFalse(hits)
        await self.client.put(url, json=case)
        await self.mem.delete_session(self.sid)
        _, hits = await chat(other, "查历史案例：XR8991 点击失效")
        self.assertFalse(hits)

    async def test_business_survives_graph_cleanup(self):
        kb = AsyncMock(return_value={})
        requests = []
        with (
            patch.dict(TOOL_EXECUTORS, kb_search=kb),
            patch.multiple(settings, retrieval_mode="dense", semantic_routing=False),
            patch("app.agent.loop.get_llm_client", return_value=Script()),
        ):
            for question in (
                "Android 2.0 的 Button 组件怎么绑定点击事件？",
                "默认值是多少？",
                "那 iOS 呢？",
                "两个平台有什么区别？",
            ):
                response = await self.client.post(
                    "/api/chat", json=dict(session_id=self.sid, question=question)
                )
                self.assertEqual(parse(response)[-1]["type"], "done")
                requests.append(kb.await_args_list[0])
                kb.reset_mock()
        first, implicit, second, third = requests
        self.assertEqual(implicit.kwargs["scope"], first.kwargs["scope"])
        self.assertIn("默认值", second.args[0])
        self.assertEqual(first.kwargs["scope"]["platform"], "android")
        self.assertEqual(
            second.kwargs["scope"], dict(platform="ios", component="button", version="2.0")
        )
        self.assertNotIn("android", second.args[0].lower())
        self.assertEqual(third.kwargs["scope"]["platform"], ["android", "ios"])
        self.assertFalse(any("business" in msg for msg in (await self.mem.load(self.sid)).messages))

    async def test_window_and_summary_retry(self):
        self.enterContext(patch.object(settings, "memory_turns", 1))
        async with self.mem.engine.begin() as c:
            for question in ("first", "second", "third"):
                rows = [dict(role="user", content=question), dict(role="assistant", content="ok")]
                await self.mem.append_rows(c, self.sid, rows, rows)
        self.assertEqual((await self.mem.load(self.sid)).messages[0]["content"], "third")
        summary = dict(facts=["first"], excluded=[], hypotheses=[], unresolved=[])
        answers = iter(["invalid", json.dumps(summary)])

        async def stream(prompt):
            yield next(answers)

        with patch("app.services.memory.get_llm_client") as client:
            client.return_value.stream_chat = stream
            await self.mem.maybe_compress(self.sid)
            self.assertEqual((await self.mem.snapshot(self.sid))[1].cursor_id, 0)
            await self.mem.maybe_compress(self.sid)
        self.assertEqual(json.loads((await self.mem.load(self.sid)).running_summary), summary)
        self.assertEqual(len(await self.mem.load_archive(self.sid)), 7)
        self.assertEqual((await self.mem.history(self.sid, "first", 1))[0]["collection"], "history")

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
        # A greeting now bypasses search entirely. Exercise model-planned fan-out.
        self.req.question = "请查两个相关概念"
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
                    # Wait for a durable LangGraph task output, not just a tool return.
                    async with self.mem.engine.connect() as conn:
                        saved = await conn.scalar(
                            select(graph_writes.c.task).where(
                                graph_writes.c.rid == rid, graph_writes.c.channel == "results"
                            )
                        )
                    if saved:
                        break
                    await asyncio.sleep(0.02)
            await manager.close()
            interrupted = await manager.lookup(rid)
            self.assertEqual(interrupted["status"], "interrupted")
            replay = await self.client.get(f"/api/runs/{rid}/events?after={interrupted['seq']}")
            self.assertEqual(replay.text, "")
            await self.mem.engine.dispose()
            await self.mem.open()
            resumed = await self.client.post(f"/api/runs/{rid}/resume")
            self.assertEqual(parse(resumed)[-1]["type"], "done", resumed.text)
            self.assertEqual(seen, ["fast", "slow", "slow"])
            sources = [e["documents"][0]["index"] for e in parse(resumed) if e["type"] == "sources"]
            self.assertEqual(sources, [1, 2])
            async with self.mem.engine.connect() as conn:
                for table in (checkpoints, graph_writes):
                    self.assertIsNone(
                        await conn.scalar(select(table.c.rid).where(table.c.rid == rid))
                    )

    async def test_cancel_active_graph(self):
        started, stopped = asyncio.Event(), asyncio.Event()

        class Slow:
            async def stream_chat_with_tools(self, messages, tools):
                started.set()
                try:
                    yield dict(type="token", content="incomplete")
                    await asyncio.sleep(60)
                finally:
                    stopped.set()

        with patch("app.agent.loop.get_llm_client", return_value=Slow()):
            response = await manager.start(self.req, generate)
            rid = response.headers["X-Run-ID"]
            await asyncio.wait_for(started.wait(), 5)
            self.assertEqual((await manager.cancel(rid))["status"], "cancelled")
            self.assertTrue(stopped.is_set())
        async with self.mem.engine.connect() as conn:
            for table in (checkpoints, graph_writes):
                self.assertIsNone(await conn.scalar(select(table.c.rid).where(table.c.rid == rid)))
        self.assertEqual(len(await self.mem.load_archive(self.sid)), 1)

    async def test_graph_budget_across_resume(self):
        from app.core.budget import current_budget

        class Metered:
            async def stream_chat_with_tools(self, messages, tools):
                budget = current_budget.get()
                await budget.reserve("mock")
                await budget.settle(
                    "mock", dict(prompt_tokens=1, completion_tokens=1, total_tokens=2)
                )
                yield dict(type="token", content="partial")
                raise RuntimeError("failed stream")

        with (
            patch.object(settings, "run_model_calls", 1),
            patch("app.agent.loop.get_llm_client", return_value=Metered()),
        ):
            r = await self.client.post("/api/chat", json=self.req.model_dump())
            self.assertEqual(parse(r)[-1]["budget"]["calls"], 1)
            rid = r.headers["X-Run-ID"]
            r = await self.client.post(f"/api/runs/{rid}/resume")
            self.assertEqual(parse(r)[-1]["code"], "budget_exceeded")
            self.assertFalse(any(e["type"] == "token" for e in parse(r)))
            self.assertFalse(parse(r)[-1]["resumable"])
            self.assertEqual((await self.client.post(f"/api/runs/{rid}/resume")).status_code, 409)

    async def test_vision_resume(self):
        seen = []

        class Parser:
            last_usage = dict(total_tokens=7, model="vision")
            cache_hit = False

            async def stream_parse(self, images, scene, note):
                seen.append(scene)
                yield "仅根据知识库回答："
                yield "401"

        body = dict(self.req.model_dump(), images=[PNG], scene="ocr", question="")
        with (
            patch("app.agent.visual.get_vision_parser", return_value=Parser()),
            patch.dict(
                TOOL_EXECUTORS, kb_search=AsyncMock(side_effect=AssertionError("unauthorized"))
            ),
        ):
            from app.agent.loop import build_graph
            build_graph.cache_clear()
            async def direct(s):
                raise RuntimeError("interrupted after parsing")

            with patch("app.agent.loop.direct", direct):
                r = await self.client.post("/api/chat", json=body)
            build_graph.cache_clear()
            rid = r.headers["X-Run-ID"]
            self.assertEqual(parse(r)[-1]["type"], "error")
            with patch("app.agent.loop.get_llm_client", return_value=Script()):
                r = await self.client.post(f"/api/runs/{rid}/resume")
            events = parse(r)
            self.assertEqual(events[-1]["type"], "done", events)
            self.assertEqual(events[-1]["usage"]["total_tokens"], 7)
            self.assertEqual([e["content"] for e in events if e["type"] == "token"], ["仅根据知识库回答：401"])
            self.assertEqual(seen, ["ocr"])
            self.assertEqual(sum(e["type"] == "vision_done" for e in events), 1)
            self.assertFalse(any(e["type"] == "kb_searching" for e in events))
            self.assertNotIn("base64", str((await self.mem.load(self.sid)).messages))

    @unittest.skipIf(os.getenv("ROMA_TEST_DB"), "只在临时库测试清理")
    async def test_governance(self):
        from app.services.database import feedback, runs, sessions, events
        from app.services.privacy import cache_dir
        from sqlalchemy import update

        self.enterContext(patch.multiple(settings, redact_sensitive=True, retain_images=False))
        self.req.question = "请翻译 user@example.com"
        with patch("app.agent.loop.get_llm_client", return_value=Script("联系 13800138000")):
            response = await self.client.post("/api/chat", json=self.req.model_dump())
        rid = response.headers["X-Run-ID"]
        self.assertEqual(parse(response)[-1]["type"], "done", response.text)
        self.assertNotIn("13800138000", response.text)
        url = f"/api/sessions/{self.sid}"
        feedback_url = f"{url}/feedback/{rid}"
        item = dict(question="检查 192.168.1.2", correction="访问 https://internal/path")
        self.assertEqual((await self.client.put(feedback_url, json=item)).status_code, 200)
        self.assertEqual((await self.client.put(
            feedback_url.replace(self.sid, "wrong_sid"), json=item
        )).status_code, 404)
        page = (await self.client.get(url + "/messages?limit=2")).json()
        self.assertEqual(page["reported"], [rid])
        self.assertNotIn("example.com", str(page))
        self.assertEqual(len(page["messages"]), 2)
        older = (await self.client.get(url + "/messages", params={
            "before": page["next_before"]
        })).json()
        self.assertEqual(older["messages"][0]["content"], "legacy")
        self.assertIsNone(older["next_before"])
        self.assertEqual((await self.client.get(url + "/messages?limit=101")).status_code, 422)
        async with self.mem.engine.connect() as c:
            row = (await c.execute(select(feedback).where(feedback.c.rid == rid))).one()
            self.assertEqual((row.question, row.correction), ("检查 [内网地址]", "访问 [链接]"))
        await self.client.delete(feedback_url)
        self.assertFalse((await self.client.get(url + "/messages")).json()["reported"])
        await self.client.put(feedback_url, json=item)
        cache = cache_dir(self.sid)
        cache.mkdir(parents=True)
        (cache / "example.txt").write_text("private")
        async with self.mem.engine.begin() as c:
            await c.execute(update(sessions).where(sessions.c.sid == self.sid).values(updated=1))
            await c.execute(update(runs).where(runs.c.sid == self.sid).values(created=1))
        with patch.object(settings, "retention_days", 1):
            await manager.expire_sessions()
        self.assertFalse(cache.exists())
        self.assertEqual(await self.mem.load_archive(self.sid), [])
        async with self.mem.engine.connect() as c:
            for table in (feedback, runs, events):
                self.assertIsNone(await c.scalar(select(table.c.rid).where(table.c.sid == self.sid)))

    async def test_design_rejects_unverified_and_forgets_images(self):
        from app.services.privacy import cache_dir
        from test_verification import ENOUGH, BAD

        class Vision:
            async def stream_chat_with_tools(self, *args, **kwargs):
                yield dict(type="token", content="按钮不一致 13800")
                yield dict(type="token", content="138000")

        claim = "按钮宽度差 99 像素。[资料1]"
        with (
            patch.multiple(settings, retain_images=False, redact_sensitive=True, vision_model="test"),
            patch.dict(TOOL_EXECUTORS, kb_search=AsyncMock(return_value=dict(kb_results=[]))),
            patch("app.services.vision.get_llm_client", return_value=Vision()),
            patch("app.agent.loop.get_llm_client", return_value=Script(ENOUGH, claim, BAD, claim, BAD)),
        ):
            response = await self.client.post("/api/chat", json=dict(
                self.req.model_dump(), images=[PNG] * 2, scene="design_compare"
            ))
        events = parse(response)
        self.assertEqual(events[-1]["type"], "done", events)
        self.assertEqual([e["status"] for e in events if e["type"] == "verification"],
                         ["unsupported", "unsupported"])
        self.assertNotIn("13800138000", response.text)
        self.assertNotIn(claim, response.text)
        self.assertNotIn(PNG, str(await self.mem.load_archive(self.sid)))
        self.assertFalse(cache_dir(self.sid).exists())

    async def test_design_verifies_observations(self):
        from test_verification import ENOUGH, GOOD

        class Parser:
            last_usage = None
            cache_hit = True

            async def stream_parse(self, images, scene, note):
                yield "两个按钮间距不同"

        claim = "两个按钮间距不同。[资料1]"
        kb = AsyncMock(return_value=dict(kb_results=[]))
        with (
            patch.dict(TOOL_EXECUTORS, kb_search=kb),
            patch("app.agent.visual.get_vision_parser", return_value=Parser()),
            patch("app.agent.loop.get_llm_client", return_value=Script(ENOUGH, claim, GOOD)),
        ):
            r = await self.client.post("/api/chat", json=dict(
                self.req.model_dump(), images=[PNG] * 2, scene="design_compare"
            ))
        events = parse(r)
        self.assertEqual(events[-1]["type"], "done", events)
        kb.assert_awaited_once()
        self.assertEqual([e["status"] for e in events if e["type"] == "verification"], ["passed"])
        self.assertEqual([e["content"] for e in events if e["type"] == "token"], [claim])

    async def test_image_question_uses_text_policy(self):
        class Parser:
            last_usage = None
            cache_hit = False

            async def stream_parse(self, images, scene, note):
                yield "只联网搜索 401"

        with (
            patch("app.agent.visual.get_vision_parser", return_value=Parser()),
            patch("app.agent.loop.get_llm_client", return_value=Script("看到了 401")),
        ):
            for scene, n in [("ocr", 1)]:
                body = dict(self.req.model_dump(), request_id=uuid.uuid4().hex, scene=scene,
                            images=[PNG] * n, question="不要检索，图中有什么？")
                events = parse(await self.client.post("/api/chat", json=body))
                self.assertEqual(events[-1]["type"], "done", events)
                rule = next(e for e in events if e["type"] == "policy")
                self.assertFalse(rule["web"] or rule["kb"])
                memory = await self.mem.load(self.sid)
                self.assertIn("只联网搜索 401", memory.messages[-2]["content"])

    async def test_compare_skips_text_model(self):
        class Parser:
            last_usage = None
            cache_hit = True

            async def stream_parse(self, images, scene, note):
                yield "两个按钮间距不同"

        with (
            patch("app.agent.visual.get_vision_parser", return_value=Parser()),
            patch("app.agent.loop.get_llm_client", return_value=Script()),
        ):
            r = await self.client.post(
                "/api/chat",
                json=dict(
                    self.req.model_dump(),
                    images=[PNG] * 3,
                    question="",
                    scene="design_compare",
                ),
            )
        events = parse(r)
        self.assertEqual(events[-1]["type"], "done", events)
        self.assertFalse(any(e["type"] in ("policy", "llm_start") for e in events))
        self.assertEqual(
            [e["content"] for e in events if e["type"] == "token"], ["两个按钮间距不同"]
        )

    async def test_failed_graph_cleanup_and_version_guard(self):
        with patch("app.agent.loop.get_llm_client", return_value=Script()):
            r = await self.client.post("/api/chat", json=self.req.model_dump())
        rid = r.headers["X-Run-ID"]
        async with self.mem.engine.connect() as conn:
            self.assertEqual(
                await conn.scalar(select(checkpoints.c.rid).where(checkpoints.c.rid == rid)), rid
            )
        with patch.object(settings, "run_model_calls", 99):
            self.assertEqual((await self.client.post(f"/api/runs/{rid}/resume")).status_code, 409)
        await manager.delete(self.sid)
        async with self.mem.engine.connect() as conn:
            for table in (checkpoints, graph_writes):
                self.assertIsNone(await conn.scalar(select(table.c.rid).where(table.c.rid == rid)))

    async def test_images_do_not_enter_context(self):
        archive = [dict(role="user", content="图片", images=[PNG])]
        ctx = [dict(role="user", content="ocr")]
        async with self.mem.engine.begin() as c:
            await self.mem.append_rows(c, self.sid, archive, ctx)
        self.assertEqual(await self.mem.last_images(self.sid), archive[0]["images"])
        self.assertEqual((await self.mem.load(self.sid)).messages[-1], ctx[0])

    async def test_resume_inside_verification_never_streams_draft(self):
        from test_verification import BAD, CLAIM, ENOUGH, GOOD, WRONG

        kb = AsyncMock(return_value=dict(kb_results=[dict(id="x", text="上限为三次。")]))
        entered = asyncio.Event()

        async def pause(*_):
            entered.set()
            await asyncio.sleep(45)

        self.req.force_verify = True
        self.req.question = "上限是多少？"
        with patch.dict(TOOL_EXECUTORS, kb_search=kb):
            with (
                patch("app.agent.loop.get_llm_client", return_value=Script(ENOUGH, WRONG)),
                patch("app.agent.flow.verify_claims", side_effect=pause),
            ):
                response = await manager.start(self.req, generate)
                rid = response.headers["X-Run-ID"]
                await asyncio.wait_for(entered.wait(), 5)
                await manager.close()
                interrupted = await manager.lookup(rid)
            self.assertEqual(interrupted["status"], "interrupted")
            replay = await self.client.get(f"/api/runs/{rid}/events?after={interrupted['seq']}")
            self.assertEqual(replay.text, "")
            await self.mem.engine.dispose()
            await self.mem.open()
            with patch("app.agent.loop.get_llm_client", return_value=Script(BAD, CLAIM, GOOD)):
                resumed = await self.client.post(f"/api/runs/{rid}/resume")
            events = parse(resumed)
            self.assertEqual(events[-1]["type"], "done", resumed.text)
            all_events = (await self.client.get(f"/api/runs/{rid}/events")).text
            self.assertNotIn(WRONG, all_events)
            self.assertEqual([e["content"] for e in events if e["type"] == "token"], [CLAIM])
            self.assertEqual((await self.mem.load_archive(self.sid))[-1]["content"], CLAIM)
            self.assertEqual(events[-1]["usage"]["total_tokens"], 15)
            kb.assert_awaited_once()

    async def test_no_release_when_verification_budget_runs_out(self):
        from test_verification import ENOUGH, WRONG

        from app.core.budget import current_budget

        class Metered(Script):
            async def stream_chat_with_tools(self, messages, tools):
                meter = current_budget.get()
                await meter.reserve("test")
                async for event in super().stream_chat_with_tools(messages, tools):
                    yield event
                await meter.settle("test", dict(prompt_tokens=1, completion_tokens=2))

        kb = AsyncMock(return_value=dict(kb_results=[dict(id="x", text="上限为三次。")]))
        with (
            patch.dict(TOOL_EXECUTORS, kb_search=kb),
            patch.object(settings, "run_model_calls", 2),
            patch("app.agent.loop.get_llm_client", return_value=Metered(ENOUGH, WRONG)),
        ):
            r = await self.client.post(
                "/api/chat",
                json=dict(session_id=self.sid, question="上限是多少？", force_verify=True),
            )
        self.assertEqual(parse(r)[-1]["code"], "budget_exceeded")
        self.assertNotIn(WRONG, r.text)
        self.assertEqual(len(await self.mem.load_archive(self.sid)), 1)

    async def test_followup_immediately_after_done(self):
        for i in range(3):
            with patch("app.agent.loop.get_llm_client", return_value=Script("ok")):
                r = await self.client.post(
                    "/api/chat", json=dict(session_id=self.sid, question=f"q{i}")
                )
                self.assertEqual(r.status_code, 200)
                self.assertEqual(parse(r)[-1]["type"], "done")
        self.assertEqual(len(await self.mem.load_archive(self.sid)), 7)

    async def test_invalid_request_never_creates_run(self):
        for extra in [
            dict(question="  "),
            dict(images=["bad"], scene="ocr"),
            dict(images=["data:image/png;base64,???"], scene="ocr"),
            dict(images=[PNG], scene="unknown"),
            dict(images=[PNG], scene="layout_misalign"),
            dict(images=[PNG], scene="console_error"),
            dict(images=[PNG] * 9, scene="design_compare"),
            dict(images=[], scene="ocr"),
            dict(images=[PNG], scene="design_compare"),
            dict(images=["data:image/png;base64,AA=="], scene="ocr"),
        ]:
            response = await self.client.post("/api/chat", json={**self.req.model_dump(), **extra})
            self.assertEqual(response.status_code, 413 if len(extra.get("images", [])) > 8 else 422)
            self.assertNotIn("x-run-id", response.headers)
        self.assertFalse(manager.active)

    async def test_slow_stream_backfills_without_duplicates(self):
        unblock, filled = asyncio.Event(), asyncio.Event()

        async def mock(req, run):
            # Keep distinct event metadata to force backfill beyond the live tail.
            for n in range(152):
                yield dict(type="token", content=str(n), part=n)
            yield dict(type="guard", message="flushed")
            filled.set()
            await unblock.wait()
            run.turn = ([dict(role="assistant", content="ok")],) * 2
            yield dict(type="done")

        response = await manager.start(self.req, mock)
        it = response.body_iterator

        def seq(frame):
            return int(frame.splitlines()[0].split(":")[1])

        received = [seq(await anext(it))]
        await asyncio.wait_for(filled.wait(), 5)
        rid = response.headers["X-Run-ID"]
        self.assertEqual(len(manager.live[rid].tail), 128)
        received.append(seq(await anext(it)))
        unblock.set()
        received.extend([seq(s) async for s in it])
        self.assertEqual(received, list(range(1, 156)))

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
