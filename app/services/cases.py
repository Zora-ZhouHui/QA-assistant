"""工作区内明确确认的案例。只保存用户提交的文本，不复制聊天或截图。"""

import json
import re

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import JSON, delete, insert, select, type_coerce

from app.services.database import cases, dump, events, runs, stamp
from app.services.memory import get_memory_service
from app.services.privacy import redact
from app.services.retrieval.admission import codes


class Case(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    problem: str = Field(min_length=2, max_length=300)
    solution: str = Field(min_length=2, max_length=1500)


async def confirm(sid, rid, case):
    async with get_memory_service().engine.begin() as c:
        completed = select(runs.c.rid).where(
            runs.c.sid == sid, runs.c.rid == rid, runs.c.status == "completed"
        )
        if not await c.scalar(completed.with_for_update()):
            return False
        policy = await c.scalar(
            select(events.c.payload)
            .where(events.c.rid == rid, events.c.kind == "policy")
            .order_by(events.c.seq.desc())
            .limit(1)
        )
        scope = json.loads(policy).get("scope", {}) if policy else {}
        await c.execute(delete(cases).where(cases.c.rid == rid))
        await c.execute(
            insert(cases).values(
                sid=sid, rid=rid, scope=dump(scope), updated=stamp(),
                problem=redact(case.problem), solution=redact(case.solution)
            )
        )
        return True


async def confirmed_ids(sid, ids):
    async with get_memory_service().engine.connect() as c:
        return list(await c.scalars(select(cases.c.rid).where(cases.c.sid == sid, cases.c.rid.in_(ids))))


async def forget(sid, rid):
    async with get_memory_service().engine.begin() as c:
        await c.execute(delete(cases).where(cases.c.sid == sid, cases.c.rid == rid))


def features(text):
    terms = set()
    for word in re.findall(r"[a-z0-9_]+|[一-龥]+", text.casefold()):
        if word.isascii():
            terms.add(word)
        else:
            terms.update(word[i : i + 2] for i in range(len(word) - 1))
    return terms


async def recall(query, scope, k, identifiers):
    terms = features(query)
    if not terms:
        return []
    # Bound the recent window within the requested scope, including on MySQL
    # where the stored column is LONGTEXT containing JSON.
    tags = type_coerce(cases.c.scope, JSON)
    stmt = select(cases.c.rid, cases.c.scope, cases.c.problem, cases.c.solution)
    for key, value in scope.items():
        stmt = stmt.where(tags[key].as_string() == value)
    async with get_memory_service().engine.connect() as c:
        rows = (await c.execute(stmt.order_by(cases.c.updated.desc()).limit(500))).all()
    hits = []
    for row in rows:
        tags = json.loads(row.scope)
        if any(tags.get(key) != value for key, value in scope.items()):
            continue
        if identifiers - codes(row.problem):
            continue
        words = features(row.problem)
        overlap = len(terms & words)
        score = 2 * overlap / (len(terms) + len(words))
        if score < 0.25:
            continue
        hits.append(
            dict(
                id=row.rid,
                collection="cases",
                source="已确认案例 · " + row.problem,
                text=f"用户确认的处理记录，适用条件 {tags}。问题：{row.problem}\n解决方法：{row.solution}",
                score=score,
            )
        )
    return sorted(hits, key=lambda h: -h["score"])[: min(3, k)]
