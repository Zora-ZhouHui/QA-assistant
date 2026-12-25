"""Worker-scoped admission. A cancelled caller does not free a running CPU job."""

import asyncio
import threading
from contextlib import asynccontextmanager, nullcontext
from functools import wraps

from app.config import settings
from app.core.budget import current_budget


@asynccontextmanager
async def slot(resource):
    loop = asyncio.get_running_loop()
    if not hasattr(loop, "_roma_slots"):
        loop._roma_slots = {}
    sem = loop._roma_slots.setdefault(
        resource, asyncio.Semaphore(getattr(settings, resource + "_limit"))
    )
    await asyncio.wait_for(sem.acquire(), settings.resource_wait_seconds)
    try:
        yield
    finally:
        sem.release()


def limit_stream(fn):
    @wraps(fn)
    async def stream(*args, **kwargs):
        resource = kwargs.pop("resource", "llm")
        budget = current_budget.get()
        # When metered, settle the preceding call before spending the remaining balance.
        gate = (
            budget.serial
            if budget and (settings.run_cost_cny or settings.run_output_tokens)
            else nullcontext()
        )
        async with gate, slot(resource):
            async for event in fn(*args, **kwargs):
                yield event

    return stream


jobs = set()


async def retrieve_cpu(fn, *args):
    gate = slot("retrieval")
    await gate.__aenter__()

    async def work():
        try:
            return await asyncio.to_thread(fn, *args)
        finally:
            await gate.__aexit__(None, None, None)

    task = asyncio.create_task(work())
    jobs.add(task)

    def finished(t):
        jobs.discard(t)
        if not t.cancelled():
            t.exception()

    task.add_done_callback(finished)
    return await asyncio.shield(task)


rerank_gate = threading.BoundedSemaphore(settings.rerank_limit)
