import json
from pathlib import Path
import tempfile
import unittest

from ablations.dashboard import trial_snapshot
from ablations.test_ablation import trial


class DashboardTests(unittest.TestCase):
    def test_failed_slo_is_valid_and_retry_does_not_double_count(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "ablations/results/full/1000/chat/rate-1/repeat-0"
            for attempt, valid in ((1, False), (2, True)):
                target = base / f"attempt-{attempt:03d}"
                target.mkdir(parents=True)
                data = trial("1000")
                data["summary"]["meets_slo"] = False
                data["summary"]["errors"] = 0 if valid else 1
                (target / "trial.json").write_text(json.dumps(data))
            current = root / "ablations/results/full/1000/chat/rate-2/repeat-0/attempt-001"
            current.mkdir(parents=True)
            (current / "protocol.json").write_text(json.dumps(
                {"config": "1000", "workload": "chat", "rate": 2, "repeat": 0}))
            snapshot = trial_snapshot(root)
            self.assertEqual(len(snapshot["trials"]), 1)
            self.assertTrue(snapshot["trials"]["1000/chat/1/0"]["valid"])
            self.assertFalse(snapshot["trials"]["1000/chat/1/0"]["summary"]["meets_slo"])
            self.assertEqual(snapshot["invalid_attempts"], 1)
            self.assertEqual(snapshot["active"]["rate"], 2)
            self.assertNotIn("requests", snapshot["trials"]["1000/chat/1/0"])


if __name__ == "__main__":
    unittest.main()
