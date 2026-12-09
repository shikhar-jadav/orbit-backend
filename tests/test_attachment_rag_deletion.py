import unittest
from unittest.mock import MagicMock, patch

from attachment_rag import delete_attachment_chunks


class AttachmentRagDeletionTests(unittest.TestCase):
    def test_delete_targets_only_requested_thread_and_attachment(self):
        fake_store = MagicMock()
        with patch("attachment_rag._ensure_attachments_collection", return_value=True):
            deleted = delete_attachment_chunks(
                thread_id="thread-1",
                attachment_id="attachment-1",
                qdrant_store=fake_store,
            )

        self.assertTrue(deleted)
        fake_store.client.delete.assert_called_once()
        kwargs = fake_store.client.delete.call_args.kwargs
        self.assertEqual(kwargs["collection_name"], "orbit_attachments")
        self.assertTrue(kwargs["wait"])


if __name__ == "__main__":
    unittest.main()
