"""Loopback SSE load test using temporary SQLite, mock LLM and real run manager."""

import argparse
import asyncio
import json
import math
import socket
import tempfile
import time
import uuid
from pathlib import Path
from unittest.mock import patch

import httpx
import uvicorn

from app.config import settings
from app.core.capacity import slot
from app.main import app


class MockLLM:
    async def stream_chat_with_tools(self, messages, tools):
        async with slot("llm"):
            await asyncio.sleep(0.2)
            yield dict(type="token", content=messages[-1]["content"])
            await asyncio.sleep(0.1)


async def wave(client, n):
    async def request():
        t = time.monotonic()
        sid = uuid.uuid4().hex
        payload = dict(
            session_id=sid, request_id=uuid.uuid4().hex, question=sid, web_search_enabled=False
        )
        async with client.stream("POST", "/api/chat", json=payload) as r:
            if r.status_code == 429:
                return "rejected", 0, 0
            r.raise_for_status()
            answer = ""
            ttft = 0
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                e = json.loads(line[5:])
                if e["type"] == "token":
                    ttft = ttft or time.monotonic() - t
                    answer += e["content"]
                if e["type"] == "done":
                    elapsed = time.monotonic() - t
                    break
            else:
                return "failed", 0, 0
        history = (await client.get(f"/api/sessions/{sid}/messages")).json()["messages"]
        valid = answer == sid and [m["content"] for m in history] == [sid, sid]
        return "ok" if valid else "mismatch", elapsed, ttft

    start = time.monotonic()
    rows = await asyncio.gather(*(request() for _ in range(n)))
    duration = time.monotonic() - start
    ok = sorted(x[1] for x in rows if x[0] == "ok")

    def percentile(data, p):
        return round(1000 * data[math.ceil(len(data) * p) - 1], 1) if data else None

    return dict(
        concurrency=n,
        **{
            status: sum(x[0] == status for x in rows)
            for status in ("ok", "failed", "rejected", "mismatch")
        },
        qps=round(len(ok) / duration, 2),
        p50=percentile(ok, 0.5),
        p95=percentile(ok, 0.95),
        p99=percentile(ok, 0.99),
        ttft_p95=percentile(sorted(x[2] for x in rows if x[0] == "ok"), 0.95),
    )


async def main(out):
    with (
        tempfile.TemporaryDirectory() as tmp,
        socket.socket() as sock,
        patch.object(settings, "data_dir", Path(tmp)),
        patch.object(settings, "database_url", ""),
        patch.object(settings, "retrieval_mode", "bm25"),
        patch("app.agent.loop.get_llm_client", return_value=MockLLM()),
    ):
        (Path(tmp) / "faqs.json").write_bytes(Path("data/faqs.json").read_bytes())
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            while not server.started:
                if task.done():
                    await task
                    raise RuntimeError("startup failed")
                await asyncio.sleep(0.05)
            await app.state.index_task
            async with httpx.AsyncClient(
                base_url="http://127.0.0.1:" + str(sock.getsockname()[1]),
                timeout=30,
                trust_env=False,
            ) as c:
                (await c.get("/health/ready")).raise_for_status()
                rows = [await wave(c, n) for n in [1, 5, 10, 20, 50]]
        finally:
            server.should_exit = True
            await task
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))
    print(rows)
    if any(r["failed"] or r["mismatch"] or not r["ok"] for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("data/eval_runs/v6/load.json"))
    asyncio.run(main(**vars(p.parse_args())))
