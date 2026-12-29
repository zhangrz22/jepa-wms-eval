"""Print, without running, the benchmark commands for a fresh single-GPU comparison."""
import argparse
import csv
import shlex

if __package__:
    from . import verify
else:
    import verify


PLANNERS = {
    "Original CEM": "original-cem", "CEM-Opt": "optcem", "iCEM": "icem",
    "MPPI": "mppi", "GradCEM": "gradcem", "SPAR": "spar", "SpecCEM": "optcem-spectral",
    "SpecCEM-5": "spar-short",
}


def options(row, icem_profile):
    name = row["method"]
    if name == "COSTGRAD":
        args = ["--selector", "costgrad", "--tokens", "128"]
    else:
        args = ["--planner", PLANNERS[name]]
    if name == "iCEM":
        args += ["--icem-profile", icem_profile]
    if row["task"] == "reach-wall":
        return ["metaworld", row["model"], "--variant", "reach-wall", "--hand-guidance", *args]
    return [row["task"], row["model"], *args]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=list(verify.REPORTED))
    parser.add_argument("--icem-profile", choices=("original", "balanced"), default="original")
    parser.add_argument("--print-config", action="store_true", help="append --print-config to each command")
    args = parser.parse_args()
    verify.check_sha(verify.CSV.read_bytes(), verify.CSV_SHA, verify.CSV.name)
    with verify.CSV.open(encoding="utf-8", newline="") as src:
        for row in csv.DictReader(src):
            if args.method and row["method"] != args.method:
                continue
            command = ["bash", "jepa-wms/scripts/benchmark.sh", *options(row, args.icem_profile)]
            if args.print_config:
                command.append("--print-config")
            print(shlex.join(command))


if __name__ == "__main__":
    main()
