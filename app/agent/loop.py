"""LangGraph owns execution, fan-out and task recovery. The API owns SSE delivery."""

from contextlib import aclosing
from functools import lru_cache, partial
from typing import AsyncGenerator

from langgraph.graph import END, START, StateGraph

from app.agent.dispatch import admit, dispatch, merge, read_tool
from app.agent.flow import (
    Services,
    Turn,
    after_model,
    evidence,
    finish,
    model,
    policy,
    prescribe,
    route,
    verify,
)
from app.agent.tools import TOOL_EXECUTORS
from app.agent.tools.vision_lookup import make_executor
from app.agent.visual import direct, parse_image
from app.config import settings
from app.core.contracts import SessionMemory
from app.core.llm import get_llm_client
from app.services.graph_store import SQLGraphSaver
from app.services.memory import get_memory_service
from app.services.publication import still_published


class DocumentExpired(RuntimeError):
    """检查点引用的资料已失效。"""


class PublicationUnavailable(RuntimeError):
    """恢复时无法读取文档清单。"""


class GraphIncomplete(RuntimeError):
    """执行流结束时未获得终态。"""


@lru_cache(maxsize=2)
def build_graph(engine=None):
    g = StateGraph(Turn, context_schema=Services)
    for node in (
        parse_image,
        direct,
        policy,
        prescribe,
        model,
        admit,
        read_tool,
        merge,
        evidence,
        verify,
        finish,
    ):
        g.add_node(node)
    g.add_conditional_edges(
        START, lambda s: "parse_image" if s["scene"] else "policy", ["parse_image", "policy"]
    )
    g.add_conditional_edges(
        "parse_image", lambda s: "policy" if s["instruction"] else "direct", ["policy", "direct"]
    )
    g.add_edge("direct", END)
    for origin in ("policy", "evidence"):
        g.add_conditional_edges(origin, route, ["prescribe", "model", "finish"])
    g.add_edge("prescribe", "admit")
    g.add_conditional_edges("model", after_model, ["admit", "finish", "verify"])
    g.add_conditional_edges("admit", dispatch, ["read_tool", "merge"])
    g.add_edge("read_tool", "merge")
    g.add_edge("merge", "evidence")
    g.add_conditional_edges(
        "verify", lambda s: "model" if s["repair"] else "finish", ["model", "finish"]
    )
    g.add_edge("finish", END)
    return g.compile(checkpointer=SQLGraphSaver(engine) if engine is not None else None)


def replay(values):
    # The new attempt starts with an empty UI. Only replay committed node outputs.
    for doc in values.get("agent", {}).get("documents", []):
        yield dict(
            type="sources" if doc["tool"] != "web_search" else "web_sources",
            documents=[doc],
            round=doc["retrieval_round"],
            elapsed_ms=0,
        )
    yield from values.get("lookups", [])
    if values.get("answer") and not values.get("direct_done") and not values.get("strict"):
        yield dict(type="token", content=values["answer"])


class AgentService:
    async def run_stream(
        self,
        question: str,
        memory: SessionMemory | None = None,
        web_search_enabled: bool = False,
        session_id: str | None = None,
        top_k: int | None = None,
        run=None,
        images: list[str] | None = None,
        scene: str = "",
        force_verify: bool = False,
        baseline: bool = False,
        scope=None,
    ) -> AsyncGenerator[dict, None]:
        executors = TOOL_EXECUTORS.copy()
        if session_id and await get_memory_service().last_images(session_id, exists_only=True):
            executors["vision_lookup"] = make_executor(session_id)
        if top_k is not None:
            executors["kb_search"] = partial(executors["kb_search"], top_k=top_k)
        services = Services(get_llm_client(), memory, executors, images or [], session_id)
        graph = build_graph(get_memory_service().engine if run else None)
        config = {"recursion_limit": max(25, 6 * settings.search_max_rounds + 8)}
        initial = dict(
            force_verify=force_verify,
            baseline=baseline,
            scope=scope or {},
            scene=scene if images else "",
            question=question,
            web=web_search_enabled,
            instruction=question,
        )
        vision_sent = False
        final = None
        if run:
            config["configurable"] = {"thread_id": run.id}
        if run and run.resuming:
            previous = await graph.aget_state(config)
            if previous.values:
                try:
                    current = still_published(previous.values.get("agent", {}).get("documents", []))
                except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
                    raise PublicationUnavailable("文档清单不可用") from exc
                if not current:
                    raise DocumentExpired("文档已失效，请重新提问")
                initial = None
                if previous.values.get("vision"):
                    vision_sent = True
                    yield previous.values["vision"]
                for event in replay(previous.values):
                    yield event
                if not previous.next and (
                    previous.values.get("check") or previous.values.get("direct_done")
                ):
                    final = previous.values
        if final is None:
            stream = graph.astream(
                initial,
                config,
                context=services,
                stream_mode=["custom", "values"],
                durability="sync" if run else None,
                version="v1",
            )
            async with aclosing(stream):
                async for kind, data in stream:
                    if kind == "custom":
                        yield data
                        continue
                    if not vision_sent and data.get("vision"):
                        vision_sent = True
                        yield data["vision"]
                    if data.get("check") or data.get("direct_done"):
                        final = data
            if not final:
                raise GraphIncomplete("执行图未到达终态")
            if final.get("fallback") and not final.get("strict"):
                yield dict(type="token", content=final["fallback"])
        if run:
            run.business = final.get("business", memory.business if memory else {})
        if final.get("direct_done"):
            yield dict(type="token", content=final["answer"])
            return
        if final.get("strict"):
            # Delay delivery until the verified graph state is durable, even on resume.
            for line in final["answer"].splitlines(keepends=True):
                yield dict(type="token", content=line)
        yield final["check"]
        if final["usage"]["total_tokens"]:
            yield dict(
                type="usage",
                usage=final["usage"],
                llm_calls=final["calls"],
                model=settings.llm_model,
            )


@lru_cache
def get_agent_service() -> AgentService:
    return AgentService()
