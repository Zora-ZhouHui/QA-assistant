"""LangGraph async checkpoint adapter for Roma's existing SQL transaction boundary.

One thread per run, one root graph. LangGraph owns the checkpoint format,
scheduling and replay. No synchronous APIs, history branching or subgraphs.
"""

import json

from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    CheckpointTuple,
    get_checkpoint_id,
    get_checkpoint_metadata,
)
from sqlalchemy import Column, Integer, LargeBinary, String, Text, delete, insert, select
from sqlalchemy.dialects.mysql import LONGBLOB, LONGTEXT
from sqlalchemy.dialects.mysql import insert as mysql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from app.services.database import body, dump, key, pk, table

blob = LargeBinary().with_variant(LONGBLOB(), "mysql")

checkpoints = table(
    "graph_checkpoints",
    pk("rid"),
    pk("cid"),
    Column("parent", key),
    Column("meta", body),
    Column("codec", String(32)),
    Column("payload", blob),
)
graph_writes = table(
    "graph_writes",
    pk("rid"),
    pk("cid"),
    pk("task"),
    Column("idx", Integer, primary_key=True, autoincrement=False),
    # 仅用于恢复时排序，任务路径可能超过标识符的 128 字符限制。
    Column("path", Text().with_variant(LONGTEXT(collation="utf8mb4_bin"), "mysql")),
    Column("channel", key),
    Column("codec", String(32)),
    Column("payload", blob),
)


async def clear_graph(conn, ids):
    for t in (graph_writes, checkpoints):
        await conn.execute(delete(t).where(t.c.rid.in_(ids)))


def thread(config):
    c = config["configurable"]
    if c.get("checkpoint_ns"):
        raise ValueError("Roma only persists root graphs")
    return c["thread_id"]


def reference(rid, cid):
    return {"configurable": {"thread_id": rid, "checkpoint_id": cid, "checkpoint_ns": ""}}


class SQLGraphSaver(BaseCheckpointSaver):
    def __init__(self, engine):
        super().__init__()
        self.engine = engine

    async def aget_tuple(self, config):
        rid = thread(config)
        query = select(checkpoints).where(checkpoints.c.rid == rid)
        if cid := get_checkpoint_id(config):
            query = query.where(checkpoints.c.cid == cid)
        async with self.engine.connect() as conn:
            row = (await conn.execute(query.order_by(checkpoints.c.cid.desc()).limit(1))).first()
            if not row:
                return None
            parts = await conn.execute(
                select(graph_writes)
                .where(graph_writes.c.rid == rid, graph_writes.c.cid == row.cid)
                .order_by(graph_writes.c.path, graph_writes.c.task, graph_writes.c.idx)
            )
        return CheckpointTuple(
            reference(rid, row.cid),
            self.serde.loads_typed((row.codec, row.payload)),
            json.loads(row.meta),
            reference(rid, row.parent) if row.parent else None,
            [(w.task, w.channel, self.serde.loads_typed((w.codec, w.payload))) for w in parts],
        )

    async def aput(self, config, checkpoint, metadata, new_versions):
        rid, cid = thread(config), checkpoint["id"]
        codec, payload = self.serde.dumps_typed(checkpoint)
        async with self.engine.begin() as conn:
            await conn.execute(
                insert(checkpoints).values(
                    rid=rid,
                    cid=cid,
                    parent=get_checkpoint_id(config),
                    codec=codec,
                    payload=payload,
                    meta=dump(get_checkpoint_metadata(config, metadata)),
                )
            )
        return reference(rid, cid)

    async def aput_writes(self, config, writes, task_id, task_path=""):
        rid, cid = thread(config), get_checkpoint_id(config)
        mysql = self.engine.dialect.name == "mysql"
        rows = []
        for i, (channel, value) in enumerate(writes):
            # Never serialize the provider's exception (may include credentials).
            if channel == "__error__":
                value = "node failed"
            codec, payload = self.serde.dumps_typed(value)
            rows.append(
                dict(
                    rid=rid,
                    cid=cid,
                    task=task_id,
                    path=task_path,
                    idx=WRITES_IDX_MAP.get(channel, i),
                    channel=channel,
                    codec=codec,
                    payload=payload,
                )
            )
        if not rows:
            return
        # Keep ordinary task outputs immutable and replace special writes on retry.
        special = all(row["idx"] < 0 for row in rows)
        stmt = (mysql_insert if mysql else sqlite_insert)(graph_writes)
        if mysql:
            updates = (
                dict(codec=stmt.inserted.codec, payload=stmt.inserted.payload)
                if special
                else dict(idx=stmt.inserted.idx)
            )
            stmt = stmt.on_duplicate_key_update(**updates)
        elif special:
            stmt = stmt.on_conflict_do_update(
                set_=dict(codec=stmt.excluded.codec, payload=stmt.excluded.payload)
            )
        else:
            stmt = stmt.on_conflict_do_nothing()
        async with self.engine.begin() as conn:
            await conn.execute(stmt, rows)
