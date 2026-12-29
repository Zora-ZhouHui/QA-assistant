"""Single-worker SQL persistence. Keep transactions short, never across model calls."""

import json
import time
from pathlib import Path

from sqlalchemy import (
    BigInteger,
    Column,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    event,
    update,
)
from sqlalchemy.dialects.mysql import LONGTEXT
from sqlalchemy.ext.asyncio import create_async_engine

metadata = MetaData()
body = Text().with_variant(LONGTEXT(), "mysql")
key = String(128).with_variant(String(128, collation="utf8mb4_bin"), "mysql")


def table(name, *columns):
    return Table(name, metadata, *columns, mysql_charset="utf8mb4")


def pk(name):
    return Column(name, key, primary_key=True)


sessions = table(
    "sessions",
    pk("sid"),
    Column("summary", body),
    Column("cursor_id", Integer, default=0),
    Column("version", Integer, default=0),
    Column("title", String(128)),
    Column("updated", BigInteger),
    Column("size", Integer, default=0),
    Column("generation", key),
)
messages = table(
    "messages",
    Column("id", Integer, primary_key=True),
    Column("sid", key, index=True),
    Column("archive", body),
    Column("context", body),
)
runs = table(
    "runs",
    pk("rid"),
    Column("sid", key, index=True),
    Column("request_id", key, unique=True),
    Column("digest", key),
    Column("status", String(20)),
    Column("input_json", body),
    Column("checkpoint", body),
    Column("seq", Integer, default=0),
    Column("created", BigInteger),
)
events = table(
    "events",
    pk("rid"),
    Column("seq", Integer, primary_key=True, autoincrement=False),
    Column("sid", key, index=True),
    Column("payload", body),
    Column("stamp", BigInteger),
    Column("kind", String(48)),
)
cases = table(
    "confirmed_cases",
    pk("rid"),
    Column("sid", key, index=True),
    Column("problem", body, nullable=False),
    Column("solution", body, nullable=False),
    Column("scope", body, nullable=False),
    Column("updated", BigInteger, index=True),
)
feedback = table(
    "answer_feedback",
    pk("rid"),
    Column("sid", key, index=True),
    Column("question", body, nullable=False),
    Column("correction", body, nullable=False),
    Column("updated", BigInteger, index=True),
)
imports = table("legacy_imports", pk("sid"))


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def stamp():
    return time.time_ns()


def engine_for(url):
    from app.config import settings

    args = {}
    if url.startswith("mysql+"):
        args["charset"] = "utf8mb4"
    if url.startswith("mysql+") and settings.mysql_public_key:
        args["server_public_key"] = Path(settings.mysql_public_key).read_bytes()
    # SQLite serializes writers. Queue short transactions in asyncio rather than
    # sending many blocked writers to SQLite's busy handler and worker threads.
    pool = {"pool_pre_ping": True}
    if url.startswith("sqlite+") and ":memory:" not in url:
        pool = {"pool_size": 1, "max_overflow": 0}
    engine = create_async_engine(url, hide_parameters=True, connect_args=args, **pool)
    if engine.dialect.name == "sqlite":

        @event.listens_for(engine.sync_engine, "connect")
        def pragmas(dbapi, _):
            cur = dbapi.cursor()
            cur.execute("PRAGMA busy_timeout=5000")
            cur.execute("PRAGMA journal_mode=WAL")
            cur.close()

    return engine


async def initialize(engine):
    async with engine.begin() as c:
        await c.run_sync(metadata.create_all)
        # This application owns the database exclusively for one worker.
        await c.execute(update(runs).where(runs.c.status == "running").values(status="interrupted"))
