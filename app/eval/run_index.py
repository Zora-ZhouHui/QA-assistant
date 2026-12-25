"""Compare single and batch upserts on the same sample, without touching live indexes."""

import argparse
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from app.config import settings
from app.core.embeddings import get_embedder
from app.core.vectorstore import VectorStore
from app.eval.dataset import sample_faqs
from app.services.embedding_snapshot import EmbeddingSnapshot
from app.services.faq_indexer import sync_faq


def measure(n):
    rows = sample_faqs(n)
    groups = {}
    for row in rows:
        groups.setdefault(row.source, []).append(row)
    get_embedder().embed_documents([rows[0].question])
    times = []
    for size in (1, 64):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(settings, "data_dir", Path(d)),
            patch.object(settings, "faq_batch_size", size),
            patch("app.services.faq_indexer.load_faqs_by_source", return_value=groups),
        ):
            store = VectorStore()
            store.count_faq()
            snapshot = EmbeddingSnapshot(settings.embedding_input_file)
            with (
                patch("app.services.faq_indexer.get_vector_store", return_value=store),
                patch("app.services.faq_indexer.get_snapshot", return_value=snapshot),
            ):
                start = time.monotonic()
                counts = sync_faq()
                times.append(time.monotonic() - start)
                if (
                    counts["indexed"] != len(rows)
                    or sync_faq()["skipped"] != len(rows)
                    or store.count_faq() != len(rows)
                ):
                    raise RuntimeError(counts)
                print("batch", size, "seconds", times[-1], flush=True)
    print("reduction", 1 - times[1] / times[0])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=100)
    measure(**vars(p.parse_args()))
