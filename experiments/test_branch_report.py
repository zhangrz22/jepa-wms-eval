"""Regression checks for the independent timing archive, without a GPU."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from branch_report import ROOT, audit_live, load_run, read, report

ARCHIVE = ROOT / "results/2026-12-15/branches"


class TimingArchiveTest(unittest.TestCase):
    def setUp(self):
        self.model, self.split = "dino-wm", "fresh84"
        self.rows = read(ARCHIVE, self.model, self.split)
        self.rules = json.loads((ARCHIVE / "gates.json").read_text())

    def test_strict_check_still_rejects_archive(self):
        with self.assertRaisesRegex(AssertionError, "33, 'iter0_min_cost'"):
            audit_live(ARCHIVE, self.model, self.split, self.rows, self.rules)

    def test_within_run_mismatch_is_never_allowed(self):
        live = load_run(ARCHIVE / "live" / self.model / self.split,
                        ARCHIVE / "manifests/pusht_fresh84.json", False)
        # Even a known discrepancy between runs cannot excuse an arm mismatch.
        live[33]["results"]["guarded5"]["iter0_min_cost"] = self.rows[33]["first"]
        with patch("branch_report.load_run", return_value=live):
            with self.assertRaisesRegex(AssertionError, "33, 'iter0_min_cost'"):
                audit_live(ARCHIVE, self.model, self.split, self.rows, self.rules, [])

    def test_unrecorded_drift_blocks_output(self):
        def changed_probe(root, model, split):
            rows = read(root, model, split)
            if (model, split) == (self.model, self.split):
                rows[33]["first"] += 1e-12
            return rows

        with tempfile.TemporaryDirectory() as tmp, patch("branch_report.read", changed_probe):
            with self.assertRaisesRegex(ValueError, "Cross-run discrepancies"):
                report(ARCHIVE, Path(tmp), verify_archive=True)
            self.assertFalse((Path(tmp) / "summary.json").exists())


if __name__ == "__main__":
    unittest.main()
