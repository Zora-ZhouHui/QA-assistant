"""Validate proposals before fan-out and assign references only after fan-in."""

import asyncio
import logging
import time

from langgraph.runtime import Runtime
from langgraph.types import Overwrite, Send

from app.agent.flow import Services, Turn
from app.agent.policy import retry_query
from app.services.retrieval.admission import classify, codes, eligible
from app.agent.state import AgentState, tool_query
from app.config import settings

# Preserve the most conservative band regardless of subquery order. Only probe
# results and medium matches require assessment outside strict mode.
BAND_PRIORITY = {
    "": 0,
    "empty": 1,
    "low": 2,
    "high": 3,
    "uncalibrated": 4,
    "uncalibrated_probe": 5,
    "medium": 6,
}

START_EVENTS = {
    "kb_search": "kb_searching",
    "web_search": "searching",
    "vision_lookup": "vision_lookup",
}


async def admit(s: Turn, runtime: Runtime[Services]):
    agent = AgentState.restore(s["agent"])
    allowed = {t["function"]["name"] for t in s["schemas"]}
    reserved, jobs = set(), []
    round_no = s["round_no"] + 1
    messages = [
        *s["messages"],
        dict(role="assistant", content=None, tool_calls=s["plan"]),
    ]
    for call in s["plan"]:
        func = call.get("function", {})
        name, arguments = func.get("name", ""), func.get("arguments", "")
        q = tool_query(arguments)
        key = (name, " ".join(q.casefold().split()))
        reply = dict(role="tool", tool_call_id=call.get("id", ""), content="")
        messages.append(reply)
        if name not in allowed or name not in runtime.context.executors:
            error = "工具未授权"
        elif not q:
            error = "检索词格式错误或超长"
        elif key in agent.seen or key in reserved:
            error = "重复调用已拦截，请换关键词或使用已有证据"
        elif len(agent.calls) >= settings.max_tool_calls:
            error = "工具预算耗尽"
        else:
            reserved.add(key)
            agent.calls.append(name)
            jobs.append(
                dict(
                    slot=len(messages) - 1,
                    name=name,
                    arguments=arguments,
                    query=q,
                    scope=s.get("scope"),
                    recall=s.get("recall"),
                    required_codes=sorted(codes(s["query"])),
                )
            )
            runtime.stream_writer(dict(type=START_EVENTS[name], query=q, round=round_no))
            continue
        reply["content"] = error
        runtime.stream_writer(dict(type="guard", message=error, tool=name))
    return dict(
        round_no=round_no,
        messages=messages,
        jobs=jobs,
        agent=agent.snapshot(),
    )


def dispatch(s: Turn):
    return [Send("read_tool", job) for job in s["jobs"]] or "merge"


async def read_tool(job: dict, runtime: Runtime[Services]):
    start = time.monotonic()
    kwargs = {}
    if job["name"] == "kb_search":
        if job.get("required_codes") and not job.get("recall"):
            kwargs["required_codes"] = job["required_codes"]
        if job.get("scope"):
            kwargs["scope"] = job["scope"]
        if job.get("recall"):
            kwargs.update(recall=job["recall"], session_id=runtime.context.session_id)
    try:
        result = await asyncio.wait_for(
            runtime.context.executors[job["name"]](job["arguments"], **kwargs),
            settings.tool_timeout_seconds,
        )
    except asyncio.TimeoutError:
        result = {"output": "工具执行超时", "error": "timeout"}
    except Exception:
        logging.getLogger("app.agent").exception("工具执行失败")
        result = {"output": "工具执行异常", "error": "exception"}
    return dict(
        results=[
            dict(
                slot=job["slot"],
                result=result,
                elapsed=round((time.monotonic() - start) * 1000),
            )
        ]
    )


def format_doc(d, kb):
    i = d["index"]
    if kb:
        tag = " · FAQ" if d.get("collection") == "faq" else ""
        return f"【资料{i}】(来源: {d.get('source', '')}{tag})\n{d.get('text', '')}"
    return f"[资料{i}] {d.get('title', '')}\n来源：{d.get('source', '')}\n{d.get('text', '')}"


async def merge(s: Turn, runtime: Runtime[Services]):
    agent = AgentState.restore(s["agent"])
    messages = list(s["messages"])
    lookups = list(s["lookups"])
    results = {r["slot"]: r for r in s["results"]}
    added, unavailable = 0, False
    confidence = ""
    pending = []
    for job in s["jobs"]:
        slot, name, q = job["slot"], job["name"], job["query"]
        result, elapsed = results[slot]["result"], results[slot]["elapsed"]
        vision = (result.get("vision_text") or "").strip()
        rows = result.get("kb_results") or result.get("web_results") or []
        if name == "kb_search":
            if rows and rows[0].get("unavailable_collections"):
                warning = "部分知识源不可用：" + ",".join(rows[0]["unavailable_collections"])
                messages[0] = {
                    **messages[0],
                    "content": messages[0]["content"] + warning + "。回答中说明限制。",
                }
                runtime.stream_writer(dict(type="guard", message=warning, tool=name))
            rows = eligible(
                rows, can_assess=s["strict"] or (settings.evidence_check and not s.get("baseline"))
            )
            decision = classify(rows)
            band = decision["band"]
            if s["probe"] and band == "uncalibrated":
                band = "uncalibrated_probe"
            if BAND_PRIORITY[band] > BAND_PRIORITY[confidence]:
                confidence = band
            runtime.stream_writer(
                dict(type="retrieval_quality", **decision, probe=s["probe"], count=len(rows))
            )
            if band == "low":
                # No weak text or source cards enter the generation context.
                agent.seen.add((name, " ".join(q.casefold().split())))
                rows = []
                result = {"output": "检索相关度不足，无法据此回答。", "error": "low_relevance"}
        docs = agent.add(name, q, rows, s["round_no"])
        if vision or rows:
            agent.seen.add((name, " ".join(q.casefold().split())))
        if vision or docs:
            agent.successful.add(name)
        if vision:
            added += 1
            content = "截图重看结果：" + vision
            event = dict(
                type="vision_lookup_done",
                query=q,
                chars=len(vision),
                usage=result.get("usage"),
                elapsed_ms=elapsed,
            )
            lookups.append(event)
        elif docs:
            added += len(docs)
            kb = name == "kb_search"
            content = "\n\n".join(format_doc(d, kb) for d in docs)
            event = dict(
                type="sources" if kb else "web_sources",
                documents=docs,
                round=s["round_no"],
                elapsed_ms=elapsed,
            )
        else:
            if name == "kb_search" and result.get("error") in {
                "timeout",
                "unavailable",
                "exception",
            }:
                unavailable = True
            if (
                name == "kb_search"
                and name in s["required"]
                and s["round_no"] == 1
                and not rows
                and result.get("error") in (None, "empty", "low_relevance")
                and not s.get("baseline")
                and not s.get("recall")
                and settings.query_rewrite
            ):
                agent.seen.add((name, " ".join(q.casefold().split())))
                rewritten = retry_query(q)
                if (
                    rewritten
                    and (name, rewritten.casefold()) not in agent.seen
                    and [name, rewritten] not in pending
                    and len(pending) + len(agent.calls) < settings.max_tool_calls
                ):
                    pending.append([name, rewritten])
            error = "没有新增证据" if rows else result.get("output") or "检索无结果"
            content = error + " 可改写关键词补查，不得虚构依据。"
            event = dict(
                type="search_failed",
                query=q,
                message=error,
                reason=result.get("error", "duplicate" if rows else "empty"),
            )
        messages[slot] = {**messages[slot], "content": content}
        runtime.stream_writer(event)
    fallback = ""
    if unavailable and not agent.successful and not (s["scene"] == "design_compare" and not s["required"]):
        agent.stop = "kb_unavailable"
        fallback = "本地知识库服务暂不可用，无法核实答案。请稍后重试或提供相关资料。"
    strict = s["strict"]
    if s["probe"] and not added and not unavailable:
        # Low-score general query. A mandatory/forced lookup never takes this path.
        agent.stop = "outside_kb"
        messages[-1]["content"] = (
            "本地库没有相关资料。仅可回答通用知识，禁止声称已核实内部事实或编造引用。"
        )
    agent.stagnant = 0 if added else agent.stagnant + 1
    return dict(
        agent=agent.snapshot(),
        messages=messages,
        added=added,
        pending=pending,
        probe=False,
        confidence=confidence,
        strict=strict,
        verification=s["verification"] if strict else "skipped",
        lookups=lookups,
        fallback=fallback,
        jobs=[],
        results=Overwrite([]),
        plan=[],
    )
