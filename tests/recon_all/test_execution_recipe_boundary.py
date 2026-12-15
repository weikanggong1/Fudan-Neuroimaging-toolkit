"""The scoped guard also rejects aliases and restores the caller's environment."""
import os
from pathlib import Path
import sys
import tempfile
import unittest

from fnit.recon_all.execution_recipe import original_stage_guard


class ExecutionRecipeBoundaryTest(unittest.TestCase):
    def test_dynamic_guard_blocks_stage_and_alias_and_restores_environment(self):
        key = 'FNIT_RECON_FORBID_ORIGINAL_STAGES'
        previous = os.environ.get(key)
        with tempfile.TemporaryDirectory() as folder:
            alias = Path(folder) / 'unrecognized-alias'
            alias.symlink_to(Path(folder) / 'mris_inflate')
            with original_stage_guard(enabled=True) as record:
                self.assertEqual(os.environ[key], '1')
                for executable in ('mri_segment', str(alias), 'fnit_n4_itk'):
                    with self.subTest(executable=executable), self.assertRaises(RuntimeError):
                        sys.audit('subprocess.Popen', executable, [], None, None)
                sys.audit('subprocess.Popen', sys.executable, [], None, None)
            self.assertEqual(len(record['attempted_forbidden']), 3)
        self.assertEqual(os.environ.get(key), previous)
        # The installed audit hook is inert outside the scoped production call.
        sys.audit('subprocess.Popen', 'mri_segment', [], None, None)
