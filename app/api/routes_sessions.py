"""会话管理接口：列出 / 创建 / 删除 / 读取历史消息。

会话记忆的存储与校验复用 app.services.memory.MemoryService：
  - SQL 归档，首次启动导入已有 JSONL
  - session_id 由前端生成 UUID 传入，后端只做白名单校验（防路径穿越）
"""

import uuid

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field, ConfigDict
from sqlalchemy import delete, insert, select

from app.services.database import feedback, runs, stamp
from app.services.privacy import redact

from app.services.cases import Case, confirm, confirmed_ids, forget
from app.services.memory import get_memory_service

router = APIRouter(prefix="/api/sessions", tags=["sessions"])


@router.get("")
async def list_sessions() -> dict:
    """列出所有会话（按最后活跃时间倒序）。"""
    sessions = await get_memory_service().list_sessions()
    return {"sessions": sessions}


@router.post("")
async def create_session() -> dict:
    """创建新会话，返回 session_id。

    会话在首次完整回答时持久化，
    这里只生成一个合法 UUID 并返回，前端立刻切换为当前会话。
    """
    session_id = uuid.uuid4().hex
    return {"session_id": session_id}


@router.delete("/{session_id}")
async def delete_session(session_id: str) -> dict:
    """删除指定会话及其全部消息。"""
    try:
        from app.services.runtime import manager

        await manager.delete(session_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"ok": True}


@router.get("/{session_id}/messages")
async def get_session_messages(
    session_id: str,
    limit: int = Query(40, ge=1, le=100),
    before: int | None = Query(None, ge=1, le=2**63 - 1),
) -> dict:
    """最新一页起，按消息 ID 向前翻页，页内正序。"""
    try:
        messages, cursor = await get_memory_service().archive_page(session_id, limit, before)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    ids = [m["run_id"] for m in messages if m.get("run_id")]
    async with get_memory_service().engine.connect() as c:
        reported = list(
            await c.scalars(
                select(feedback.c.rid).where(feedback.c.sid == session_id, feedback.c.rid.in_(ids))
            )
        )
    return dict(
        messages=messages,
        next_before=cursor,
        reported=reported,
        confirmed=await confirmed_ids(session_id, ids),
    )


@router.get("/{session_id}/trace")
async def get_session_trace(session_id: str) -> dict:
    """读取指定会话的执行轨迹（决策/检索过程），供历史会话回放。

    与 /messages 读取对话原文互补：这里返回 llm_start/searching/sources 等
    观测事件的正序列表，前端据此还原右侧执行日志面板。
    """
    try:
        events = await get_memory_service().load_trace(session_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"events": events}


@router.put("/{session_id}/cases/{run_id}")
async def confirm_case(session_id: str, run_id: str, case: Case):
    """手动确认或修改此轮的处理方案，可在本工作区跨会话召回。"""
    if not await confirm(session_id, run_id, case):
        raise HTTPException(404, "未找到已完成的会话任务")
    return {"ok": True}


@router.delete("/{session_id}/cases/{run_id}")
async def withdraw_case(session_id: str, run_id: str):
    await forget(session_id, run_id)
    return {"ok": True}


class Correction(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    question: str = Field(min_length=1, max_length=4096)
    correction: str = Field(min_length=2, max_length=3000)


@router.put("/{session_id}/feedback/{run_id}")
async def report(session_id: str, run_id: str, item: Correction):
    """人工整理的复现问题和期望答案仅进入回归集，不参与在线检索。"""
    async with get_memory_service().engine.begin() as c:
        target = select(runs.c.rid).where(
            runs.c.rid == run_id, runs.c.sid == session_id, runs.c.status == "completed"
        )
        if not await c.scalar(target.with_for_update()):
            raise HTTPException(404, "未找到已完成的会话任务")
        await c.execute(delete(feedback).where(feedback.c.rid == run_id))
        await c.execute(
            insert(feedback).values(
                sid=session_id,
                rid=run_id,
                question=redact(item.question),
                correction=redact(item.correction),
                updated=stamp(),
            )
        )
    return {"ok": True}


@router.delete("/{session_id}/feedback/{run_id}")
async def withdraw_feedback(session_id: str, run_id: str):
    async with get_memory_service().engine.begin() as c:
        await c.execute(
            delete(feedback).where(feedback.c.sid == session_id, feedback.c.rid == run_id)
        )
    return {"ok": True}
