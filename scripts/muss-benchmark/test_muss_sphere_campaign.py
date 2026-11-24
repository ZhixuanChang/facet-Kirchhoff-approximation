"""Campaign summaries must retain successful cached worker measurements."""
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


path = Path(__file__).with_name("run_muss_sphere_rf.py")
spec = importlib.util.spec_from_file_location("muss_sphere_runner", path)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class CampaignSummaryTests(unittest.TestCase):
    def test_muss_source_root_expands_before_adding_import_paths(self):
        with patch.dict(runner.os.environ, {"MUSS_ROOT": "~/muss"}), \
                patch.object(runner.sys, "path", []):
            root = runner.muss_imports()
            self.assertEqual(root, Path.home() / "muss")
            self.assertIn(str(Path.home() / "muss" / "tools"), runner.sys.path)

    def run_cached_campaign(self, durations):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "environment.json").write_text("{}", encoding="utf-8")
            for repeat, seconds in enumerate(durations, 1):
                directory = root / f"L0-cuda_cpp-{repeat}"
                directory.mkdir()
                process = {"exit_code": 0 if seconds is not None else -9,
                           "stderr_tail": "" if seconds is not None else "worker killed"}
                (directory / "process.json").write_text(json.dumps(process), encoding="utf-8")
                if seconds is not None:
                    response = b"cached response identity fixture"
                    (directory / "response.npz").write_bytes(response)
                    # The worker records mesh_level; the campaign must attach its
                    # own case key before grouping the successful measurements.
                    result = {"mesh_level": 0, "backend": "cuda_cpp",
                              "stages": {"engine_seconds": seconds},
                              "response_sha256": hashlib.sha256(response).hexdigest()}
                    (directory / "result.json").write_text(json.dumps(result), encoding="utf-8")
            with patch.object(runner, "OUTPUT", root), contextlib.redirect_stdout(io.StringIO()):
                runner.campaign(["0"], 3)
            return (json.loads((root / "summary.json").read_text()),
                    json.loads((root / "runs.json").read_text()))

    def test_successful_workers_produce_median_and_range(self):
        summary, runs = self.run_cached_campaign([1.0, 3.0, 2.0])
        self.assertEqual(summary, [{"case": "L0", "backend": "cuda_cpp", "status": "ok",
                                   "engine_seconds": 2.0, "engine_range": [1.0, 3.0]}])
        self.assertEqual([row["case"] for row in runs], ["L0", "L0", "L0"])

    def test_failed_repeat_keeps_successes_partial(self):
        summary, _ = self.run_cached_campaign([1.0, None, 2.0])
        self.assertEqual(summary, [{"case": "L0", "backend": "cuda_cpp", "status": "partial",
                                   "completed_repeats": 2}])


if __name__ == "__main__":
    unittest.main()
