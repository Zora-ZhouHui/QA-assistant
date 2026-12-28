"""Append-only archive, versioned summary cursor and legacy JSONL migration."""

import json
import re
import uuid
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Dict, List

from sqlalchemy import delete, insert, select, update

from app.config import settings
from app.core.context import estimate
from app.core.contracts import SessionMemory
from app.core.llm import get_llm_client
from app.services.database import (
    dump,
    engine_for,
    events,
    imports,
    initialize,
    messages,
    runs,
    sessions,
    stamp,
)
from app.services.graph_store import clear_graph

# session_id 白名单：只允许字母数字/_/-，长度 8-128。
# UUID 满足此格式；这同时防住路径穿越（../ 等）。
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,128}$")

COMPRESS_PROMPT = """下面是之前对话的片段。请提炼成不超过 300 字的要点，写入长期记忆。要求：
- 保留：用户的核心意图、已确认的结论、尚未解决的问题、关键名词的指代关系。
- 丢弃：寒暄、重复内容、已废弃的中间尝试。
- 用客观陈述，不要对话语气。

对话片段：
{transcript}"""


class MemoryService:
    # ---------- 路径与校验 ----------
    @staticmethod
    def _validate(session_id: str) -> None:
        if not _SESSION_ID_RE.match(session_id):
            raise ValueError(f"非法 session_id: {session_id!r}")

    @staticmethod
    def _read_jsonl(path: Path) -> List[Dict[str, str]]:
        """逐行读 jsonl，返回消息列表；文件不存在视为空。"""
        messages: List[Dict[str, str]] = []
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    messages.append(json.loads(line))
        return messages

    async def open(self):
        self.engine = engine_for(
            settings.database_url or f"sqlite+aiosqlite:///{settings.data_dir / 'roma.db'}"
        )
        await initialize(self.engine)
        for d in settings.sessions_dir.iterdir():
            if not d.is_dir() or not _SESSION_ID_RE.fullmatch(d.name):
                continue
            async with self.engine.begin() as c:
                if await c.scalar(select(imports.c.sid).where(imports.c.sid == d.name)):
                    continue
                await c.execute(insert(imports).values(sid=d.name))
                if await c.scalar(select(sessions.c.sid).where(sessions.c.sid == d.name)):
                    continue
                active = self._read_jsonl(d / "messages.jsonl")
                archive = self._read_jsonl(d / "archive.jsonl") or active
                summary = d / "summary.md"
                prefix = max(0, len(archive) - len(active)) if summary.exists() else 0
                if archive:
                    contexts = [dict(role=m["role"], content=m["content"]) for m in archive]
                    if active and len(active) <= len(archive):
                        contexts[-len(active) :] = active
                    await self.append_rows(c, d.name, archive, contexts, int(d.stat().st_mtime_ns))
                    if summary.exists():
                        cursor = (
                            await c.scalar(
                                select(messages.c.id)
                                .where(messages.c.sid == d.name)
                                .order_by(messages.c.id)
                                .offset(prefix - 1)
                                .limit(1)
                            )
                            if prefix
                            else 0
                        )
                        await c.execute(
                            update(sessions)
                            .where(sessions.c.sid == d.name)
                            .values(summary=summary.read_text(), cursor_id=cursor)
                        )
                for seq, e in enumerate(self._read_jsonl(d / "trace.jsonl")):
                    await c.execute(
                        insert(events).values(
                            sid=d.name,
                            rid="legacy-" + uuid.uuid4().hex,
                            seq=seq,
                            kind=e.get("type", "legacy"),
                            payload=dump(e),
                            stamp=stamp(),
                        )
                    )

    async def append_rows(self, c, sid, archive, contexts, when=None):
        self._validate(sid)
        values = dict(updated=when or stamp())
        if not await c.scalar(select(sessions.c.sid).where(sessions.c.sid == sid)):
            await c.execute(
                insert(sessions).values(
                    sid=sid,
                    title=archive[0]["content"][:30] or "截图提问",
                    generation=uuid.uuid4().hex,
                    summary="",
                    size=len(archive),
                    **values,
                )
            )
        else:
            await c.execute(
                update(sessions)
                .where(sessions.c.sid == sid)
                .values(size=sessions.c.size + len(archive), **values)
            )
        await c.execute(
            insert(messages),
            [
                dict(sid=sid, archive=dump(a), context=dump(b))
                for a, b in zip(archive, contexts, strict=True)
            ],
        )

    async def snapshot(self, sid):
        self._validate(sid)
        async with self.engine.connect() as c:
            row = (await c.execute(select(sessions).where(sessions.c.sid == sid))).first()
            if not row:
                return SessionMemory(messages=[], running_summary=""), None, []
            rows = (
                await c.execute(
                    select(messages.c.id, messages.c.context)
                    .where(messages.c.sid == sid, messages.c.id > row.cursor_id)
                    .order_by(messages.c.id)
                )
            ).all()
            return (
                SessionMemory(
                    messages=[json.loads(m.context) for m in rows], running_summary=row.summary
                ),
                row,
                [m.id for m in rows],
            )

    async def load(self, sid):
        return (await self.snapshot(sid))[0]

    async def read(self, sid, query):
        self._validate(sid)
        async with self.engine.connect() as c:
            return [json.loads(x) for x in await c.scalars(query)]

    async def last_images(self, sid, *, exists_only=False):
        self._validate(sid)
        async with self.engine.connect() as c:
            latest = await c.scalar(
                select(messages.c.id if exists_only else messages.c.archive)
                .where(messages.c.sid == sid, messages.c.archive.contains('"images":['))
                .order_by(messages.c.id.desc())
                .limit(1)
            )
            if exists_only:
                return latest is not None
            return json.loads(latest).get("images") if latest else None

    async def load_archive(self, sid):
        return await self.read(
            sid, select(messages.c.archive).where(messages.c.sid == sid).order_by(messages.c.id)
        )

    async def load_trace(self, sid):
        return await self.read(
            sid,
            select(events.c.payload)
            .where(
                events.c.sid == sid,
                events.c.kind.not_in(["token", "vision_token", "done", "error", "run"]),
            )
            .order_by(events.c.stamp, events.c.seq),
        )

    async def list_sessions(self):
        async with self.engine.connect() as c:
            return [
                dict(
                    session_id=r.sid,
                    title=r.title,
                    message_count=r.size,
                    last_active_at=datetime.fromtimestamp(r.updated / 1e9).strftime(
                        "%Y-%m-%d %H:%M"
                    ),
                )
                for r in await c.execute(select(sessions).order_by(sessions.c.updated.desc()))
            ]

    async def delete_session(self, sid):
        self._validate(sid)
        async with self.engine.begin() as c:
            await clear_graph(c, select(runs.c.rid).where(runs.c.sid == sid))
            for t in (messages, events, runs, sessions):
                await c.execute(delete(t).where(t.c.sid == sid))

    async def maybe_compress(self, session_id):
        mem, row, ids = await self.snapshot(session_id)
        if not mem.messages:
            return

        # 1) 没超阈值，不动
        capacity = settings.context_tokens - settings.output_tokens
        if (self._estimate_tokens(mem.messages) <= settings.memory_window_tokens
                and estimate(mem.messages) <= capacity // 2):
            return

        # 2) 从最老开始取出，直到剩余回落到 target 以下；至少保留最近 2 条
        remaining = list(mem.messages)
        to_compress: List[Dict[str, str]] = []
        while (
            remaining
            and (self._estimate_tokens(remaining) > settings.memory_target_tokens
                 or estimate(remaining) > capacity // 3)
            and len(remaining) > 2
        ):
            if estimate(to_compress + remaining[:2]) > capacity // 2:
                break
            to_compress.append(remaining.pop(0))
            if len(remaining) > 2 and remaining[0]["role"] == "assistant":
                to_compress.append(remaining.pop(0))

        if not to_compress:
            return

        # 3) 调 LLM 压缩（失败则放弃本轮压缩）
        transcript = self._format_messages(to_compress)
        try:
            summary = await self._compress_llm(transcript, mem.running_summary)
        except Exception:
            return
        if not summary:
            return

        async with self.engine.begin() as c:
            await c.execute(
                update(sessions)
                .where(
                    sessions.c.sid == session_id,
                    sessions.c.generation == row.generation,
                    sessions.c.version == row.version,
                )
                .values(
                    summary=summary, cursor_id=ids[len(to_compress) - 1], version=row.version + 1
                )
            )

    async def _compress_llm(self, transcript: str, existing_summary: str) -> str:
        """调用 LLM 把对话片段压成摘要。复用 stream_chat，非流式收集。"""
        messages: List[Dict[str, str]] = []
        if existing_summary:
            messages.append(
                {
                    "role": "user",
                    "content": f"已有的历史摘要（供参考，请把仍然有效的内容合并到新的完整摘要中）：\n{existing_summary}",
                }
            )
        messages.append({"role": "user", "content": COMPRESS_PROMPT.format(transcript=transcript)})

        if estimate(messages) + settings.output_tokens > settings.context_tokens:
            return ""
        parts: List[str] = []
        async for token in get_llm_client().stream_chat(messages):
            parts.append(token)
        return "".join(parts).strip()

    # ---------- 工具 ----------
    @staticmethod
    def _estimate_tokens(messages: List[Dict[str, str]]) -> int:
        # 中文粗估：主流中英 tokenizer 约 1 字 ≈ 0.75 token；偏保守，宁可早压不要爆上下文
        return int(sum(len(m["content"]) for m in messages) * 0.75)

    @staticmethod
    def _format_messages(messages: List[Dict[str, str]]) -> str:
        lines = []
        for m in messages:
            role = "用户" if m["role"] == "user" else "助手"
            lines.append(f"{role}：{m['content']}")
        return "\n\n".join(lines)


@lru_cache
def get_memory_service() -> MemoryService:
    return MemoryService()
