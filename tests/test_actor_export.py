import json
from pathlib import Path
import tempfile
import unittest

from policies.export_untrained import export


class ActorExportTests(unittest.TestCase):
    def test_untrained_export_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'new'
            metadata = export(path, seed=13)
            self.assertLess(metadata['max_abs_onnx_error'], 1e-5)
            self.assertFalse(metadata['trained'])
            self.assertFalse(metadata['hardware_deployment_allowed'])
            self.assertIsNone(metadata['q_reference'])
            self.assertEqual(json.loads((path / 'metadata.json').read_text()), metadata)
            with self.assertRaises(FileExistsError):
                export(path, seed=13)
