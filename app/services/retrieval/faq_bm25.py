"""仅使用 FAQ 题面建索引，命中后再附上答案，独立于 Chroma。"""

from functools import lru_cache

from app.services.faq_loader import load_faqs_by_source
from app.services.retrieval.sparse import BM25Index


class FAQIndex:
    def __init__(self):
        groups = load_faqs_by_source()
        if not groups or any(not isinstance(group, list) for group in groups.values()):
            raise ValueError("FAQ 数据源读取失败")
        records = [row for group in groups.values() for row in group]
        self.records = {r.faq_id: r for r in records}
        if len(records) != len(self.records):
            raise ValueError("FAQ ID 重复")
        self.index = BM25Index()
        items = [dict(id=r.faq_id, collection="faq", text=r.question) for r in records]
        if not self.index.build(items):
            raise RuntimeError(self.index.last_error or "FAQ 为空")

    def search(self, query, k):
        hits = []
        for item in self.index.search(query, k):
            if item["bm25_score"] <= 0:
                continue
            r = self.records[item["id"]]
            hits.append(
                dict(
                    item,
                    faq_id=r.faq_id,
                    source=r.source_url,
                    question=r.question,
                    text=f"问：{r.question}\n答：{r.answer}",
                )
            )
        return hits


@lru_cache
def faq_index():
    return FAQIndex()
