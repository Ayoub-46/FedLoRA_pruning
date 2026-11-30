"""The unified CLI validates coordinates before loading models or checkpoints."""

import subprocess
import sys
import unittest
from pathlib import Path


class PruningCLITest(unittest.TestCase):
    def run_cli(self, *arguments):
        return subprocess.run(
            [sys.executable, "-m", "experiments.prune_checkpoint", *arguments],
            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
        )

    def test_help_does_not_require_model_dependencies(self):
        for arguments in (("--help",), ("develop", "--help"), ("final", "--help")):
            with self.subTest(arguments=arguments):
                result = self.run_cli(*arguments)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_invalid_coordinate_combinations_fail_before_loading_checkpoint(self):
        cases = (
            ("--method", "pure", "--coordinates", "clip_block"),
            ("--method", "fp", "--coordinates", "bert_head"),
            ("--method", "anp", "--coordinates", "clip_block", "--setting", "adapter_only"),
            ("--method", "fp", "--fine-tune-epochs", "-1"),
            ("--method", "trigger_aware", "--coordinates", "clip_block"),
            ("--method", "trigger_aware", "--setting", "adapter_only",
             "--mask-scopes", "head_only"),
        )
        for arguments in cases:
            with self.subTest(arguments=arguments):
                result = self.run_cli("develop", "missing.pt", "--output-dir", "unused", *arguments)
                self.assertEqual(result.returncode, 2)
                self.assertIn("error:", result.stderr)
                self.assertNotIn("ModuleNotFoundError", result.stderr)


if __name__ == "__main__":
    unittest.main()
