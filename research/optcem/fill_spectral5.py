"""Fill only the two missing Spectral-5 cells when both evaluations finish."""
from pathlib import Path
import time

from snapshot import cell, folder


def main():
    method, task = "spectral-short", "reach-wall"
    models = ("dino-wm", "jepa-wm")
    for _ in range(360):
        exits = [folder(method, task, m) / "exit" for m in models]
        if all(p.exists() and p.read_text().strip() for p in exits):
            if any(p.read_text().strip() != "0" for p in exits):
                raise RuntimeError("Evaluation failed")
            break
        time.sleep(15)
    else:
        raise TimeoutError("Still waiting for evaluation")
    path = Path(__file__).resolve().parents[2] / "docs/EXPERIMENTS.md"
    before = path.read_text()
    lines = before.splitlines(keepends=True)
    column = next(line for line in lines if line.startswith("| 任务")).split("|").index(" Spectral-5 ")
    for model in models:
        result = cell(method, task, model)
        if not result:
            raise ValueError("Incomplete episodes")
        i, = [i for i, line in enumerate(lines) if line.startswith(f"| Reach-Wall | {model.upper()} |")]
        parts = lines[i].split("|")
        if parts[column].strip() not in ("", result):
            raise ValueError("Unexpected existing result")
        parts[column] = f" {result} "
        lines[i] = "|".join(parts)
    if path.read_text() != before:
        raise RuntimeError("Table changed during update")
    path.write_text("".join(lines))


if __name__ == "__main__":
    main()
