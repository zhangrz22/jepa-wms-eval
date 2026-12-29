"""Generate the README chart from the checked paper CSV using the standard library."""
import csv
from pathlib import Path
from xml.sax.saxutils import escape

if __package__:
    from . import verify
else:
    import verify


def render():
    verify.check_sha(verify.CSV.read_bytes(), verify.CSV_SHA, verify.CSV.name)
    with verify.CSV.open(encoding="utf-8", newline="") as stream:
        stats = verify.summarize(csv.DictReader(stream))
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="465" viewBox="0 0 1000 465" role="img">',
        '<title>Reported planning success and latency across eight task–model settings</title>',
        '<rect width="1000" height="465" rx="14" fill="#f7f9fc"/>',
        '<g font-family="DejaVu Sans, sans-serif" font-size="16" fill="#20354b">',
    ]

    def text(x, y, label, size=16, bold=False):
        weight = 700 if bold else 400
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}">{escape(label)}</text>')

    text(28, 38, "Planning with frozen world models", 24, True)
    text(635, 36, "4 tasks   /   2 models   /   RTX 3090", 17)
    text(28, 80, "Planner", bold=True)
    text(190, 80, "Mean success  ↑", bold=True)
    text(600, 80, "Median time per call  ↓", bold=True)
    names = ("SPAR", "SpecCEM", "SpecCEM-5", "iCEM", "CEM-Opt", "Original CEM", "MPPI", "GradCEM", "COSTGRAD")
    for i, name in enumerate(names):
        y = 110 + 35 * i
        _, _, rate, seconds = stats[name]
        text(28, y + 5, name, bold=name == "SPAR")
        color = "#00796b" if i == 0 else "#55789e"
        for x, value, limit, label in ((190, rate, 100, f"{rate:.2f}%"), (600, seconds, 110, f"{seconds:.2f} s")):
            for width, fill in ((270, "#e1e8f1"), (270 * value / limit, color)):
                svg.append(f'<rect x="{x}" y="{y-8}" width="{width:.2f}" height="16" rx="3" fill="{fill}"/>')
            text(x + 282, y + 5, label, bold=i == 0)
    text(28, 427, "Each setting has equal weight. Latency is the geometric mean of the eight per-setting medians.", 15)
    text(28, 449, "Original CEM open-loop latency uses four timed calls per setting. Success uses all 96 episodes.", 15)
    return "\n".join([*svg, "</g>", "</svg>", ""])


if __name__ == "__main__":
    Path(__file__).with_name("results.svg").write_text(render(), encoding="utf-8")
