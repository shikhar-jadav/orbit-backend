import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import workspace


class WorkspaceAttachmentTests(unittest.TestCase):
    def test_same_filename_keeps_distinct_uploads(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "thread"
            root.mkdir()
            with patch.object(workspace, "get_workspace_dir", return_value=root), patch.object(
                workspace, "sync_workspace_dir"
            ) as sync:
                first = workspace.save_upload_to_workspace_inputs(
                    "thread", "report.pdf", b"first", attachment_id="attachment-one"
                )
                second = workspace.save_upload_to_workspace_inputs(
                    "thread", "report.pdf", b"second", attachment_id="attachment-two"
                )

            self.assertNotEqual(first, second)
            self.assertEqual(first.read_bytes(), b"first")
            self.assertEqual(second.read_bytes(), b"second")
            self.assertTrue(first.name.endswith("_report.pdf"))
            self.assertTrue(second.name.endswith("_report.pdf"))
            self.assertEqual(sync.call_count, 2)


if __name__ == "__main__":
    unittest.main()
