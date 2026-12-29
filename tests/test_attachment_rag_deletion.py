import unittest
from unittest.mock import MagicMock, patch

from attachment_rag import delete_attachment_chunks


class AttachmentRagDeletionTests(unittest.TestCase):
    def test_delete_targets_only_requested_thread_and_attachment(self):
        fake_store = MagicMock()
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
