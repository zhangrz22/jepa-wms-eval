"""Offline regression checks for the paper's summary, including its timing exception."""

import csv
import unittest

from paper import verify


class PaperSummaryTests(unittest.TestCase):
    def setUp(self):
        with verify.CSV.open(encoding="utf-8", newline="") as src:
            self.rows = list(csv.DictReader(src))

    def test_poster_matches_original(self):
        verify.check_sha(verify.POSTER.read_bytes(), verify.SOURCE_SHA["poster.pdf"], "poster.pdf")

    def test_readme_figure(self):
        from paper.figure import render
        self.assertEqual(verify.CSV.with_name("results.svg").read_text(encoding="utf-8"), render())

    def test_paper_summary(self):
        verify.check_sha(verify.CSV.read_bytes(), verify.CSV_SHA, verify.CSV.name)
        stats = verify.summarize(reversed(self.rows))
        wins, n, macro, time = stats["SPAR"]
        self.assertEqual((wins, n), (579, 672))
        self.assertAlmostEqual(macro, 85.15625)
        self.assertEqual(round(stats["iCEM"][3] / time, 2), 1.24)
        self.assertEqual(round(stats["SpecCEM"][3] / time, 2), 5.23)

    def test_duplicate_and_missing_settings(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            verify.summarize(self.rows + self.rows[:1])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            verify.summarize(self.rows[:-1])

    def test_wrong_denominators(self):
        for row in self.rows[:1] + self.rows[6:7]:
            with self.subTest(task=row["task"]):
                original = row["planning_calls"]
                row["planning_calls"] = row["episodes"]
                with self.assertRaisesRegex(ValueError, "timing counts"):
                    verify.summarize(self.rows)
                row["planning_calls"] = original

    def test_corrupted_cell(self):
        for col, value, msg in [("successes", "61", "Table 4"),
                                ("median_planning_s", "nan", "Invalid median"),
                                ("median_planning_s", "100", "Summary differs")]:
            with self.subTest(field=col, value=value):
                changed = dict(self.rows[0], **{col: value})
                with self.assertRaisesRegex(ValueError, msg):
                    verify.summarize([changed, *self.rows[1:]])


if __name__ == "__main__":
    unittest.main()
