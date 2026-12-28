"""隔离的本地压测，真实 BM25 + HTTP + SSE + 文件 IO，模型由固定桩替代。"""

import asyncio
import json
import socket
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import uvicorn

from app.config import settings
from app.eval.run_scenarios import run
from app.main import app
from app.services.retrieval.faq_bm25 import faq_index


class Stub:
    async def stream_chat_with_tools(self, messages, tools):
        if messages[-1]["role"] == "tool":
            yield dict(type="token", content="测试回答[资料1]")
        elif "Sandbox" in messages[-1]["content"] and tools:
            yield dict(
                type="tool_calls",
                calls=[
                    dict(
                        id="stub",
                        type="function",
                        function=dict(
                            name="kb_search",
                            arguments=json.dumps(dict(query=messages[-1]["content"])),
                        ),
                    )
                ],
            )
        else:
            yield dict(type="token", content="你好")


async def main():
    faq = settings.faqs_file.read_bytes()
    with (
        tempfile.TemporaryDirectory() as tmp,
        socket.socket() as sock,
        patch.multiple(
            settings,
            data_dir=Path(tmp),
            database_url="",
            answer_mode="fast",
            semantic_routing=False,
            retrieval_mode="bm25",
            evidence_check=False,
            llm_api_key="",
            llm_model="fixture",
            memory_window_tokens=100000,
        ),
        patch("app.agent.loop.get_llm_client", return_value=Stub()),
    ):
        settings.faqs_file.write_bytes(faq)
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            while not server.started:
                if task.done():
                    await task
                    raise RuntimeError("启动失败")
                await asyncio.sleep(0.05)
            await run(
                SimpleNamespace(
                    url=f"http://127.0.0.1:{sock.getsockname()[1]}",
                    compare=True,
                    label="BM25 + scripted model / local HTTP",
                    concurrency=[1, 5, 10],
                    n=50,
                    out=Path("data/eval_runs/local.json"),
                )
            )
        finally:
            server.should_exit = True
            await task
            faq_index.cache_clear()


if __name__ == "__main__":
    asyncio.run(main())
