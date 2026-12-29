"""Recompute the reported SPAR aggregates from the supplied summary CSV."""

import argparse
import csv
import hashlib
import io
import math
import statistics
import zipfile
from pathlib import Path

CSV = Path(__file__).with_name("planning-results.csv")
POSTER = CSV.with_name("poster.pdf")
CSV_SHA = "26fc876c63405aedbdf3e7e501538d1a14ab85e42b96f9ea56b57b9a150c0a4a"
SOURCE_SHA = {
    "15_SPAR_Spectral_Planning_with.pdf": "9a50d9bb7dd0343ed91e8025b50f84d22198b6091fdf8aa0e4dbea737925f3bc",
    "poster.pdf": "46fedc09a14bb9627e56cbab6cd9509d8d8184ef37241615f22fdfaa46e060ed",
    "codl-paper-source.zip": "e3acf8a329d62d242977997dcb58cc7a22741b5ed39722db8724f5e51f76a891",
}
SETTINGS = [(task, model) for task in ("pusht", "pointmaze", "wall", "reach-wall")
            for model in ("dino-wm", "jepa-wm")]

# Tables 1, 2 and 4. Each row gives the counts in task-major order, macro
# success (%), geometric mean (seconds), then both speedups where reported.
REPORTED = {
    "Original CEM": ((62, 62, 77, 83, 61, 72, 37, 26), 70.70, 109.48, 1.00, 0.56),
    "CEM-Opt":      ((63, 62, 77, 83, 61, 72, 37, 26), 70.83, 61.11, 1.79, 1.00),
    "MPPI":         ((76, 75, 67, 76, 45, 56, 28, 23), 64.71, 61.29, 1.79, 1.00),
    "GradCEM":      ((8, 7, 71, 62, 10, 26, 39, 34),   42.97, 22.32, 4.91, 2.74),
    "COSTGRAD":     ((0, 55, 78, 73, 37, 46, 32, 4),   47.01, 44.41, 2.47, 1.38),
    "iCEM":         ((64, 58, 88, 90, 77, 85, 39, 24), 76.56, 14.39, 7.61, 4.25),
    "SPAR":         ((72, 77, 93, 91, 87, 84, 44, 31), 85.16, 11.64, 9.40, 5.25),
    "SpecCEM":      ((75, 74, 95, 95, 81, 84, 44, 31), 85.16, 60.90),
    "SpecCEM-5":    ((52, 47, 93, 87, 55, 63, 42, 30), 70.44, 7.81),
}


def check_sha(data, expected, label):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"{label} SHA-256 differs from the reviewed snapshot")


def check_sources(folder, data):
    for name, digest in SOURCE_SHA.items():
        check_sha((folder / name).read_bytes(), digest, name)
    with zipfile.ZipFile(folder / "codl-paper-source.zip") as archive:
        if archive.read(CSV.name) != data:
            raise ValueError("CSV differs from the archive member")


def summarize(rows):
    by_method = {name: {} for name in REPORTED}
    for row in rows:
        name = row["method"]
        key = row["task"], row["model"]
        if name not in REPORTED or key not in SETTINGS or key in by_method[name]:
            raise ValueError(f"Unknown or duplicate row for {name} {key}")

        closed = row["task"] == "reach-wall"
        total = 48 if closed else 96
        timed = 4 if not closed and name == "Original CEM" else total
        calls = timed * (7 if closed else 1)
        counts = int(row["episodes"]), int(row["timing_episodes"]), int(row["planning_calls"])
        if counts != (total, timed, calls):
            raise ValueError(f"Inconsistent episode or timing counts for {name} {key}")
        protocol = ("closed-loop", "on") if closed else ("open-loop", "off")
        if (row["protocol"], row["hand_guidance"]) != protocol:
            raise ValueError(f"Inconsistent protocol for {name} {key}")
        seconds = float(row["median_planning_s"])
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"Invalid median time for {name} {key}")
        by_method[name][key] = int(row["successes"]), total, seconds

    stats = {}
    for name, entries in by_method.items():
        if len(entries) != len(SETTINGS):
            raise ValueError(f"Incomplete settings for {name}")
        wins, totals, times = zip(*(entries[key] for key in SETTINGS))
        if wins != REPORTED[name][0]:
            raise ValueError(f"Success counts differ from Table 4 for {name}")
        rate = statistics.mean(100 * w / n for w, n in zip(wins, totals))
        stats[name] = sum(wins), sum(totals), rate, statistics.geometric_mean(times)

    for name, (_, _, rate, time) in stats.items():
        expected = REPORTED[name][1:]
        actual = (rate, time, stats["Original CEM"][3] / time, stats["CEM-Opt"][3] / time)
        if tuple(round(v, 2) for v in actual[:len(expected)]) != expected:
            raise ValueError(f"Summary differs from Tables 1 or 2 for {name}")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, help="Optional directory containing the three original files")
    args = parser.parse_args()
    try:
        data = CSV.read_bytes()
        check_sha(data, CSV_SHA, CSV.name)
        check_sha(POSTER.read_bytes(), SOURCE_SHA[POSTER.name], POSTER.name)
        if args.sources:
            check_sources(args.sources, data)
        stats = summarize(csv.DictReader(io.StringIO(data.decode("utf-8"))))
    except (OSError, ValueError) as error:
        parser.error(str(error))

    if args.sources:
        print("All three source digests and the archived CSV match.")
    print("Poster and 72 planner-setting rows verified. Original CEM open-loop timing uses 4 calls per setting.")
    print(f"{'Method':13} {'Wins':>8} {'Macro %':>9} {'GM(s)':>9} {'vs CEM':>9} {'vs Opt':>9}")
    for name, (wins, total, rate, time) in stats.items():
        base = stats["Original CEM"][3] / time
        opt = stats["CEM-Opt"][3] / time
        print(f"{name:13} {wins:4}/{total} {rate:9.2f} {time:9.2f} {base:8.2f}x {opt:8.2f}x")
    print("SPAR speedups relative to iCEM and full SpecCEM:",
          *(f"{stats[name][3] / stats['SPAR'][3]:.2f}x" for name in ("iCEM", "SpecCEM")))


if __name__ == "__main__":
    main()
