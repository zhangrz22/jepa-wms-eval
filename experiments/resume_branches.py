"""Resume an interrupted Push-T timing run in a new directory. No original files change."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil

from branch_study import summarize
from main_method import resolve_arms
from recover_transfer import recover


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--cut42", action="store_true")
    args = parser.parse_args()
    source = args.source.resolve()
    target = args.destination.resolve()
    assert (source / "timing.exit").read_text().strip() == "1"
    workers = 1 if args.cut42 else 4
    arms = ["main", "repeat", "cut9"] if args.cut42 else ["main", "calibrated", "guarded5"]
    splits = ["cut42"] if args.cut42 else ["val96_seed1_r8", "fresh84"]
    target.mkdir()
    for model in ("dino-wm", "jepa-wm"):
        src, dst = source / model, target / model
        dst.mkdir()
        common = source / "dino-wm"
        shutil.copytree(common / "manifests", dst / "manifests")
        if not args.cut42:
            shutil.copyfile(common / "gates.json", dst / "gates.json")
        names = resolve_arms(arms, model, splits[0])
        for folder in ("smoke", *splits):
            smoke = folder == "smoke"
            split, total = ("dev21", 21) if smoke else (folder, workers)
            ranks = [3] if smoke else range(workers)
            previous = src if (src / folder).exists() else None
            if previous:
                for rank in ranks:
                    assert (src / folder / f"exit_{rank}").exists()
            (dst / folder).mkdir()
            with ThreadPoolExecutor(max_workers=workers) as pool:
                jobs = [pool.submit(recover, previous, dst, split, model, names, i, total, label=folder)
                        for i in ranks]
                for job in jobs:
                    job.result()
            if smoke:
                r = json.loads((dst / "smoke/plans_3of21.jsonl").read_text())
                assert r["model"] == model and r["split"] == split and r["ep_id"] == 3
                assert list(r["specs"]) == names and list(r["results"]) == r["order"]
            else:
                summarize(dst, split, model)
            print(model, folder, "verified", flush=True)


if __name__ == "__main__":
    main()
