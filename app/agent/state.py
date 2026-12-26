"""请求级状态，每个新证据只分配一次全局编号。"""

import json
import re
from collections import Counter
from dataclasses import dataclass, field


def tool_query(raw):
    try:
        query = json.loads(raw).get("query")
    except (ValueError, TypeError, AttributeError):
        return ""
    return query.strip() if isinstance(query, str) and len(query) <= 4096 else ""


@dataclass
class AgentState:
    documents: dict = field(default_factory=dict)
    calls: list = field(default_factory=list)
    successful: set = field(default_factory=set)
    seen: set = field(default_factory=set)
    stagnant: int = 0
    stop: str = "completed"

    def add(self, name, query, results, turn):
        new = []
        for row in results:
            if not row.get("text", "").strip():
                continue
            key = (
                name,
                row.get("collection"),
                row.get("id") or row.get("faq_id") or (row.get("source"), row["text"]),
            )
            if key in self.documents:
                continue
            item = dict(
                row,
                index=len(self.documents) + 1,
                tool=name,
                retrieval_query=query,
                retrieval_round=turn,
            )
            self.documents[key] = item
            new.append(item)
        return new

    def snapshot(self):
        return dict(
            documents=list(self.documents.values()),
            calls=self.calls,
            successful=sorted(self.successful),
            seen=sorted(self.seen),
            stagnant=self.stagnant,
            stop=self.stop,
        )

    @classmethod
    def restore(cls, data):
        state = cls(
            calls=list(data["calls"]),
            successful=set(data["successful"]),
            seen={tuple(pair) for pair in data["seen"]},
            stagnant=data["stagnant"],
            stop=data["stop"],
        )
        for row in data["documents"]:
            state.add(row["tool"], row["retrieval_query"], [row], row["retrieval_round"])
        return state

    def citation_check(self, answer):
        ids = [int(i) for i in re.findall(r"[【\[]资料\s*(\d{1,9})[】\]]", answer)]
        return dict(
            cited=sorted(set(ids)),
            invalid=sorted({i for i in ids if not 1 <= i <= len(self.documents)}),
            repeated=sorted(i for i, n in Counter(ids).items() if n > 1),
            missing=bool(self.documents and not ids),
        )
