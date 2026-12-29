import unittest
from datetime import date
from unittest.mock import patch

from app.config import settings
from app.services.publication import publication
from app.services.retrieval.admission import admit, classify, eligible


class Governance(unittest.TestCase):
    def test_english_faq_needs_judge(self):
        with patch.multiple(
            settings,
            retrieval_mode="dense",
            min_cosine=0.45,
            faq_english_min_cosine=0.35,
            route_min_score=0.56,
        ):
            for score in (0.42, 0.51):
                faq = dict(text="answer", collection="faq", score=score)
                rows = admit("What is retrieval?", [faq], {}, set())
                self.assertEqual(classify(rows)["band"], "medium")
                self.assertEqual(eligible(rows, can_assess=False), [])
            for query, collection, score in (
                ("什么是 RAG", "faq", 0.42),
                ("What is retrieval?", "docs", 0.42),
                ("What is retrieval?", "faq", 0.31),
            ):
                row = dict(text="answer", collection=collection, score=score)
                self.assertFalse(admit(query, [row], {}, set()))

    def test_publication(self):
        path = "knowledge/version=v2/valid_from=2026-01-01/valid_until=2026-02-01/a.md"
        self.assertTrue(publication(path, date(2026, 1, 1))["active"])
        self.assertFalse(publication(path, date(2026, 2, 1))["active"])
        self.assertFalse(publication(path, date(2025, 12, 31))["active"])
        with patch.object(settings, "document_channel", "stable"):
            for folder in ("status=draft", "status=withdrawn", "valid_from=bad", "channel=beta"):
                self.assertFalse(publication(f"knowledge/{folder}/a.md")["active"])
        with patch.object(settings, "document_channel", "beta"):
            self.assertTrue(publication("knowledge/channel=beta/a.md")["active"])

    def test_document_filter_keeps_faq(self):
        from unittest.mock import Mock
        from app.services.retrieval.pipeline import HybridRetriever

        retriever = HybridRetriever.__new__(HybridRetriever)
        retriever._embedder = Mock()
        retriever._store = Mock()
        retriever._store.query.return_value = []
        retriever._store.query_faq.return_value = [dict(collection="faq", score=0.9, text="FAQ")]
        with patch("app.services.indexer.load_manifest") as manifest:
            manifest.return_value.list_all.return_value = [
                dict(doc_id="v1", source="knowledge/valid_until=2000-01-01/help.md"),
                dict(doc_id="v2", source="knowledge/version=v2/help.md"),
            ]
            rows = retriever.retrieve("help", 1, mode="dense", use_rerank=False)
        self.assertEqual(retriever._store.query.call_args.args[-1], {"v2"})
        self.assertEqual(rows[0]["collection"], "faq")

    def test_resume_requires_current_document(self):
        from app.services.publication import still_published

        doc = dict(collection="docs", doc_id="v1", source="knowledge/version=v1/help.md")
        with patch("app.services.indexer.load_manifest") as manifest:
            manifest.return_value.list_all.return_value = [doc]
            self.assertTrue(still_published([doc]))
            expired = dict(doc, source="knowledge/valid_until=2000-01-01/help.md")
            self.assertFalse(still_published([expired]))
            manifest.return_value.list_all.return_value = [dict(doc_id="v2")]
            self.assertFalse(still_published([doc]))
