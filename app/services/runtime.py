"""Single-worker admission and durable run log. SSE readers never own the producer."""

import asyncio
import hashlib
import json
import logging
import uuid
from collections import deque
from contextlib import aclosing

from fastapi import HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy import func, insert, select, update

from app.config import settings
from app.services.privacy import cache_session, redact, redact_fields
from app.core.budget import RunBudget, current_budget
from app.services.database import dump, events, runs, sessions, stamp
from app.services.graph_store import clear_graph
from app.services.memory import get_memory_service

log = logging.getLogger("roma.runtime")


class Run:
    def __init__(self, row, resuming=False):
        self.transient_images = False
        self.resuming = resuming
        self.save_lock = asyncio.Lock()
        self.id = row["rid"]
        self.sid = row["sid"]
        self.seq = row["seq"]
        self.state = json.loads(row["checkpoint"] or "{}")
        self.pending = []
        # Bounded cache of committed events only. Late subscribers fall back to SQL.
        self.tail = deque(maxlen=128)
        self.committed = self.seq
        self.last = 0
        self.turn = None
        self.business = {}
        self.changed = asyncio.Event()
        self.finished = False
        self.started = asyncio.Event()

    async def save(self, **changes):
        async with self.save_lock:
            self.state.update(json.loads(dump(changes)))
            async with get_memory_service().engine.begin() as c:
                await c.execute(
                    update(runs).where(runs.c.rid == self.id).values(checkpoint=dump(self.state))
                )

    async def emit(self, event, status=None):
        # Let an in-flight commit finish before publishing a cancellation. The
        # durable terminal record wins a race with a late cancel.
        task = asyncio.create_task(self._write(event, status))
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            await task
            raise

    async def _write(self, event, status):
        self.seq += 1
        event.update(seq=self.seq, run_id=self.id)
        self.pending.append(
            dict(
                rid=self.id,
                seq=self.seq,
                sid=self.sid,
                stamp=stamp(),
                kind=event["type"],
                payload=dump(redact_fields(event)),
            )
        )
        now = asyncio.get_running_loop().time()
        if (
            event["type"] in ("token", "vision_token")
            and len(self.pending) < 24
            and now - self.last < 0.08
        ):
            return
        values = dict(seq=self.seq)
        if status:
            values["status"] = status
            if self.transient_images or status in ("completed", "cancelled") or (
                status == "failed" and event.get("code") is None
            ):
                values.update(input_json=None, checkpoint=None)
        mem = get_memory_service()
        async with mem.engine.begin() as c:
            if "checkpoint" in values:
                await clear_graph(c, [self.id])
            if status == "completed":
                await mem.append_rows(c, self.sid, *self.turn)
            await c.execute(insert(events), self.pending)
            await c.execute(update(runs).where(runs.c.rid == self.id).values(**values))
        self.tail.extend((e["seq"], e["payload"]) for e in self.pending)
        self.committed = self.seq
        self.finished = bool(status)
        self.pending.clear()
        self.changed.set()
        self.changed = asyncio.Event()
        if event["type"] in ("token", "vision_token"):
            self.last = now


class Manager:
    def __init__(self):
        self.lock = asyncio.Lock()
        self.active = {}
        self.live = {}
        self.background = set()

    @property
    def db(self):
        return get_memory_service().engine

    async def close(self):
        tasks = [t for _, t in self.active.values()] + list(self.background)
        for t in tasks:
            t.cancel("shutdown")
        await asyncio.gather(*tasks, return_exceptions=True)
        self.lock = asyncio.Lock()

    async def join_terminal(self, sid):
        # SSE may deliver the terminal commit before the producer finalizes its
        # generator. Only join an already committed turn, never queue behind inference.
        active = self.active.get(sid)
        if active and self.live[active[0]].finished:
            task = active[1]
            if not task.done():
                await asyncio.shield(asyncio.gather(task, return_exceptions=True))
            # A completed task may still have its done callback queued.
            self.release(sid, task)

    async def delete(self, sid):
        async with self.lock:
            await self.join_terminal(sid)
            if sid in self.active:
                raise HTTPException(409, "会话执行中")
            await get_memory_service().delete_session(sid)

    async def expire_sessions(self):
        if not settings.retention_days:
            return 0
        cutoff = stamp() - settings.retention_days * 86400 * 10**9
        activity = select(sessions.c.sid, sessions.c.updated.label("ts")).union_all(
            select(runs.c.sid, runs.c.created)
        ).subquery()
        # Include failed runs without a corresponding completed chat.
        query = (select(activity.c.sid).group_by(activity.c.sid)
                 .having(func.max(activity.c.ts) < cutoff).limit(100))
        async with self.lock:
            async with self.db.connect() as c:
                expired = list(await c.scalars(query))
            removed = 0
            for sid in expired:
                if sid not in self.active:
                    await get_memory_service().delete_session(sid)
                    removed += 1
            return removed

    async def retention_loop(self):
        while True:
            try:
                removed = await self.expire_sessions()
            except Exception:
                log.exception("会话留存清理失败")
                removed = 0
            await asyncio.sleep(1 if removed >= 100 else 3600)

    def check_capacity(self, sid):
        if sid in self.active:
            raise HTTPException(409, "当前会话正在回答，请稍后重试")
        if len(self.active) >= settings.max_runs:
            raise HTTPException(429, "服务繁忙", headers={"Retry-After": "2"})

    async def start(self, req, generate, resume=False):
        sid = req.session_id
        try:
            get_memory_service()._validate(sid)
        except ValueError:
            raise HTTPException(400, "非法会话标识")
        keyed = bool(req.request_id) or resume
        data = req.model_dump(exclude={"request_id"})
        encoded = dump(data)
        digest = hashlib.sha256(encoded.encode()).hexdigest()
        if settings.redact_sensitive:
            req = req.model_copy(update={"question": redact(req.question)})
            encoded = dump(dict(data, question=req.question))
        if req.images and not settings.retain_images:
            encoded = None  # no persisted retry payload
        request_id = req.request_id or uuid.uuid4().hex
        async with self.lock:
            await self.join_terminal(sid)
            if not keyed:
                self.check_capacity(sid)
            async with self.db.begin() as c:
                row = None
                if keyed:
                    # Replays do not need the potentially large base64 input.
                    columns = [
                        runs.c.sid,
                        runs.c.rid,
                        runs.c.digest,
                        runs.c.status,
                        runs.c.seq,
                        runs.c.created,
                    ]
                    if resume:
                        columns.extend([runs.c.checkpoint, runs.c.input_json])
                    row = (
                        (await c.execute(select(*columns).where(runs.c.request_id == request_id)))
                        .mappings()
                        .first()
                    )
                if row:
                    matches = row["input_json"] == encoded if resume else row["digest"] == digest
                    if not matches or row["sid"] != sid:
                        raise HTTPException(409, "请求标识已用于不同输入")
                    if not resume:
                        latest = await c.scalar(
                            select(func.max(events.c.seq)).where(
                                events.c.rid == row["rid"], events.c.kind == "run"
                            )
                        )
                        return self.stream(row["rid"], (latest or 1) - 1)
                    if row["status"] not in ("failed", "interrupted"):
                        raise HTTPException(409, "仅能恢复失败或中断的任务")
                    if await c.scalar(
                        select(runs.c.rid).where(runs.c.sid == sid, runs.c.created > row["created"])
                    ):
                        raise HTTPException(409, "会话已有更新的请求")
                elif resume:
                    raise HTTPException(404)
                if keyed:
                    self.check_capacity(sid)
                config = [
                    "langgraph-v5-governance",
                    settings.redact_sensitive,
                    settings.retain_images,
                    settings.faq_english_min_cosine,
                    settings.document_channel,
                    settings.memory_turns,
                    settings.context_tokens,
                    settings.output_tokens,
                    settings.min_cosine,
                    settings.min_bm25,
                    settings.min_term_coverage,
                    settings.semantic_routing,
                    settings.route_min_overlap,
                    settings.route_min_score,
                    settings.route_high_score,
                    settings.route_min_gap,
                    settings.rerank_enabled,
                    settings.answer_mode,
                    settings.agent_policy,
                    settings.web_search_allowed,
                    settings.query_rewrite,
                    settings.evidence_check,
                    settings.retrieval_mode,
                    settings.max_tool_calls,
                    settings.max_consecutive_empty,
                    settings.search_max_rounds,
                    settings.llm_model,
                    settings.embedding_model,
                    settings.vision_model,
                    settings.run_model_calls,
                    settings.run_output_tokens,
                    settings.run_cost_cny,
                    settings.model_prices,
                ]
                if row:
                    if json.loads(row["checkpoint"] or "{}").get("config") != config:
                        raise HTTPException(409, "执行图版本或配置变化，请新建请求")
                    await c.execute(
                        update(runs).where(runs.c.rid == row["rid"]).values(status="running")
                    )
                else:
                    row = dict(
                        rid=uuid.uuid4().hex,
                        sid=sid,
                        request_id=request_id,
                        digest=digest,
                        status="running",
                        input_json=encoded,
                        checkpoint=dump({"config": config}),
                        seq=0,
                        created=stamp(),
                    )
                    await c.execute(insert(runs).values(**row))
            run = Run(row, resume)
            run.transient_images = bool(req.images and not settings.retain_images)
            task = asyncio.create_task(self.produce(run, req, generate, resume))
            self.live[run.id] = run
            self.active[sid] = (run.id, task)
            task.add_done_callback(lambda t: self.release(sid, t))
            return self.stream(run.id, row["seq"])

    def release(self, sid, task):
        if self.active.get(sid, (None, None))[1] is task:
            rid, _ = self.active.pop(sid)
            self.live.pop(rid).changed.set()
            if not task.cancelled() and task.exception():
                log.error("run persistence failed", exc_info=task.exception())

    async def produce(self, run, req, generate, resume):
        cache_session.set(run.sid)
        budget = RunBudget(run)
        current_budget.set(budget)
        run.started.set()
        try:
            await run.emit(dict(type="run", resumed=resume))
            async with (
                asyncio.timeout(settings.run_timeout_seconds),
                aclosing(generate(req, run)) as stream,
            ):
                async for evt in stream:
                    if evt["type"] in ("done", "error"):
                        if budget.reason:
                            evt = dict(type="error", code="budget_exceeded", message=budget.reason)
                        evt["budget"] = budget.report()
                    if evt["type"] == "done":
                        current_budget.set(None)
                        await run.emit(evt, "completed")
                        task = asyncio.create_task(get_memory_service().maybe_compress(run.sid))
                        self.background.add(task)
                        task.add_done_callback(self.background.discard)
                        return
                    if evt["type"] == "error":
                        await run.emit(evt, "failed")
                        return
                    await run.emit(evt)
            raise RuntimeError("missing terminal event")
        except asyncio.CancelledError as e:
            status = "cancelled" if e.args == ("user",) else "interrupted"
        except TimeoutError:
            status = "failed"
        except Exception:
            log.exception("run failed %s", run.id)
            status = "failed"
        if run.finished:
            return
        # In case a storage exception aborted a flush, discard uncommitted tokens
        # and roll the cursor back before writing the terminal event.
        if run.pending:
            run.seq -= len(run.pending)
            run.pending.clear()
        await run.emit(
            dict(
                type="error",
                code=status,
                budget=budget.report(),
                message="已停止" if status == "cancelled" else "运行中断，可尝试恢复",
            ),
            status,
        )

    async def lookup(self, rid):
        async with self.db.connect() as c:
            row = (await c.execute(select(runs).where(runs.c.rid == rid))).mappings().first()
        if not row:
            raise HTTPException(404)
        return row

    async def cancel(self, rid):
        async with self.lock:
            for active, task in list(self.active.values()):
                if active == rid:
                    await self.live[rid].started.wait()
                    task.cancel("user")
                    await asyncio.gather(task, return_exceptions=True)
                    return {"status": (await self.lookup(rid))["status"]}
        raise HTTPException(409, "任务未运行")

    def stream(self, rid, after):
        async def read():
            cursor = after
            while True:
                live = self.live.get(rid)
                changed = live.changed if live else None
                if live and (
                    cursor == live.committed
                    or (live.tail and live.tail[0][0] <= cursor + 1 <= live.committed)
                ):
                    # Snapshot before yielding. A slow client never holds up the writer.
                    batch = [item for item in live.tail if item[0] > cursor]
                    for cursor, payload in batch:
                        yield f"id: {cursor}\ndata: {payload}\n\n"
                    if live.finished and cursor == live.committed:
                        return
                    if cursor < live.committed:
                        continue
                    try:
                        await asyncio.wait_for(changed.wait(), 10)
                    except TimeoutError:
                        yield ": heartbeat\n\n"
                    continue
                async with self.db.connect() as c:
                    row = (
                        await c.execute(select(runs.c.status, runs.c.seq).where(runs.c.rid == rid))
                    ).first()
                    page = (
                        await c.execute(
                            select(events.c.seq, events.c.payload)
                            .where(events.c.rid == rid, events.c.seq > cursor)
                            .order_by(events.c.seq)
                            .limit(128)
                        )
                    ).all()
                for cursor, payload in page:
                    yield f"id: {cursor}\ndata: {payload}\n\n"
                if not row:
                    return
                if row.status != "running" and cursor >= row.seq:
                    if row.status == "interrupted" and (
                        not page or json.loads(page[-1].payload)["type"] != "error"
                    ):
                        yield (
                            "data: "
                            + dump(
                                dict(
                                    type="error",
                                    code="interrupted",
                                    run_id=rid,
                                    message="服务重启，任务已中断，可恢复",
                                )
                            )
                            + "\n\n"
                        )
                    return
                if len(page) < 128 and cursor >= row.seq:
                    if not changed:
                        return
                    try:
                        await asyncio.wait_for(changed.wait(), 10)
                    except TimeoutError:
                        yield ": heartbeat\n\n"

        return StreamingResponse(
            read(),
            media_type="text/event-stream",
            headers={"X-Run-ID": rid, "Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )


manager = Manager()
