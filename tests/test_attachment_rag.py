import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from attachment_rag import index_attachment_chunks, retrieve_relevant_chunks, delete_attachment_chunks


class AttachmentRagTests(unittest.TestCase):
    def test_lexical_rag_selects_relevant_chunks_in_order(self):
        chunks = [
            "Title: Annual Financial Report 2026.",
            "Section 1: Company overview and mission statement.",
            "Section 2: Marketing campaigns and brand reach.",
            "Section 3: Kubernetes cluster autoscale configuration and GPU memory limits.",
            "Section 4: Legal disclaimers and trademark notices.",
        ]
        res = retrieve_relevant_chunks(
            query="What are the Kubernetes GPU memory limits?",
            filename="report.pdf",
            chunks=chunks,
            limit=2,
            max_chars=5000,
        )
        self.assertIn("lexical RAG", res)
        self.assertIn("Annual Financial Report", res)
        self.assertIn("Kubernetes cluster autoscale", res)
        self.assertNotIn("Marketing campaigns", res)

    def test_pgvector_index_and_retrieve(self):
        fake_store = MagicMock()
        fake_store.upsert_many.return_value = 3
        fake_store.search.return_value = [{"chunk_index": 2, "content": "target"}]
        chunks = ["Intro chunk", "Filler chunk", "Target semantic chunk"]
        with patch("pgvector_store.PgVectorStore", return_value=fake_store):
            count = index_attachment_chunks(
                thread_id="t-1", attachment_id="a-1", user_id="u-1",
                filename="big.pdf", chunks=chunks, database=object(),
            )
            self.assertEqual(count, 3)
            self.assertEqual(fake_store.upsert_many.call_count, 1)
            records = fake_store.upsert_many.call_args.args[0]
            self.assertEqual(records[0]["record_type"], "attachment")
            self.assertEqual(records[0]["source_id"], "t-1:a-1")

            res = retrieve_relevant_chunks(
                query="find target", filename="big.pdf", chunks=chunks,
                thread_id="t-1", attachment_id="a-1", limit=2,
                qdrant_store=None, database=object(),
            )
        self.assertIn("semantic RAG", res)
        self.assertIn("Target semantic chunk", res)
        fake_store.search.assert_called_once()

    def test_delete_removes_only_attachment_vector_records(self):
        fake_store = MagicMock()
        fake_store.delete.return_value = 4
        with patch("pgvector_store.PgVectorStore", return_value=fake_store):
            deleted = delete_attachment_chunks(
                thread_id="thread-1", attachment_id="attachment-1", database=object()
            )
        self.assertTrue(deleted)
        fake_store.delete.assert_called_once_with(
            record_type="attachment", source_id="thread-1:attachment-1"
        )


if __name__ == "__main__":
    unittest.main()
