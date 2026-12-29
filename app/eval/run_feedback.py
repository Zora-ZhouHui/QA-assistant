"""Run manually corrected cases against a running local service."""

import argparse
import asyncio
import json
from types import SimpleNamespace

import httpx
from sqlalchemy import select

from app.config import settings
from app.eval.run_e2e import evaluate
from app.services.database import engine_for, feedback


async def run(args):
    db = engine_for(settings.database_url or f"sqlite+aiosqlite:///{settings.data_dir / 'roma.db'}")
    try:
        async with db.connect() as c:
            records = (
                await c.execute(
                    select(feedback).order_by(feedback.c.updated.desc()).limit(args.limit)
                )
            ).all()
    finally:
        await db.dispose()
    async with httpx.AsyncClient(base_url=args.url, timeout=180, trust_env=False) as client:
        for item in records:
            record = SimpleNamespace(
                faq_id=item.rid, question=item.question, answer=item.correction
            )
            result = await evaluate(client, record, item.question)
            print(
                json.dumps(
                    {
                        key: result.get(key)
                        for key in ("faq_id", "status", "correctness", "completeness", "error")
                    },
                    ensure_ascii=False,
                )
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--limit", type=int, choices=range(1, 501), metavar="N", default=50)
    asyncio.run(run(parser.parse_args()))
