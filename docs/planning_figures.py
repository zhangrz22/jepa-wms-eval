"""Rebuild the working paper figures and update the offline dashboard.

From the extracted evidence directory, run python3 docs/planning_figures.py .
The JSON files contain trajectory-bootstrap intervals from audit_plans.py.
"""
import csv
import json
import math
import statistics as stats
import sys
from pathlib import Path
from html import escape

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
DATA = Path(sys.argv[1])
OUT.mkdir(exist_ok=True)
INK, TEAL, BLUE, RUST = "#12334b", "#06746b", "#315e99", "#ae451e"
MUTED, PALE, GRID, MINT = "#465f72", "#eff4f7", "#d4dfe6", "#e0f3ee"


def rows(stem):
    with (DATA / f"{stem}_episodes.csv").open() as fp:
        return list(csv.DictReader(fp))


def pairs(stem, arm, ref="base"):
    comparisons, = json.loads((DATA / f"{stem}.json").read_text()).values()
    result, = [v for v in comparisons if (v["ref"], v["arm"]) == (ref, arm)]
    records = rows(stem)
    def by_id(key):
        rs = [r for r in records if r["arm"] == key]
        out = {int(r["ep_id"]): r for r in rs}
        assert len(out) == len(rs) == result["n"]
        return out
    a, b = by_id(ref), by_id(arm)
    assert a.keys() == b.keys() == set(range(result["n"]))
    data = [(a[i], b[i]) for i in sorted(a)]
    for x, y in data:
        assert all(x[k] == y[k] for k in ("traj_id", "offset", "ep_seed", "plan_seed", "shard"))
        for r in (x, y):
            assert ok(r) == (float(r["pos_diff"]) < 20 and float(r["angle_diff_deg"]) < 20)
    assert math.isclose(stats.median(time(x) / time(y) for x, y in data), result["speedup"])
    assert [i for i, (x, y) in enumerate(data) if ok(x) and not ok(y)] == result["lost"]
    assert [i for i, (x, y) in enumerate(data) if not ok(x) and ok(y)] == result["gained"]
    assert sum(map(ok, a.values())) == result["ref_success"]
    assert sum(map(ok, b.values())) == result["success"]
    return result, data


def time(row):
    return float(row["act_time_s"])


def ok(row):
    return row["success"] == "True"


def branch(row):
    if row["did_restart"] == "True":
        assert row["tried_correlated"] == "True"
        return 2
    return int(row["tried_correlated"] == "True")


class SVG:
    def __init__(self, h, title):
        self.items = [f'<svg xmlns="http://www.w3.org/2000/svg" width="900" height="{h}" viewBox="0 0 900 {h}"><title>{escape(title)}</title>']

    def label(self, x, y, value, size=17, color=INK, bold=False, align="start"):
        weight = 700 if bold else 400
        self.items.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-family="DejaVu Sans" font-size="{size}" fill="{color}" font-weight="{weight}">{escape(str(value))}</text>')

    def rect(self, x, y, w, h, color, r=0):
        self.items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>')

    def line(self, x, y, u, v, color=GRID, width=2, dash="none"):
        self.items.append(f'<line x1="{x}" x2="{u}" y1="{y}" y2="{v}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>')

    def point(self, x, y, r, color):
        self.items.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}"/>')

    def arrow(self, x, y, u):
        self.line(x, y, u, y, MUTED, 2.5)
        for t in (y-6, y+6):
            self.line(u-8, t, u, y, MUTED, 2.5)

    def save(self, name):
        (OUT / f"{name}.svg").write_text("\n".join(self.items + ["</svg>\n"]))


main, episodes = pairs("absolute", "rescue")
methods = [
    ("Hybrid v3.1", "原混合版", pairs("confirm", "v31")[0]),
    ("All-ten exit", "前十达标", pairs("formal", "elite")[0]),
    ("Wide first", "重启前补采样", main),
    ("Small · fixed", "先小批 · 定值", pairs("confirm", "guarded")[0]),
    ("Small · relative", "先小批 · 相对", pairs("confirm", "relative")[0]),
]
groups = [[r for _, r in episodes if branch(r) == i] for i in range(3)]
palette = (TEAL, BLUE, RUST)
assert all(t["n"] == 96 and t["ref_success"] == 61 for _, _, t in methods)
assert [len(g) for g in groups] == [67, 9, 20]
assert [sum(map(ok, g)) for g in groups] == [54, 9, 2]
assert [round(100*sum(map(time, g))/main["sum_s"]) for g in groups] == [50, 13, 37]
assert main["faster"] == 96 and main["proposal_wins"] == 17
assert (len(main["gained"]), len(main["lost"])) == (10, 6)


def comparison():
    s = SVG(264, "Seed 1 · median paired speed and executed success relative to full CEM")
    s.label(8, 20, "Policy", bold=True)
    s.label(200, 20, "Speedup", bold=True)
    s.label(397, 20, "Solved", bold=True)
    s.label(502, 20, "Success change (pp)", bold=True)
    s.label(887, 20, "Lower limit", 16, INK, True, "end")
    x = lambda v: 502 + 13.5*(v+8)
    s.rect(0, 130, 900, 38, MINT, 4)
    for v in (-8, -3, 0, 6, 12):
        c = RUST if v == -3 else MUTED
        s.line(x(v), 54, x(v), 259, c if v in (-3, 0) else GRID, 1.8, "5 4" if v == -3 else "none")
        s.label(x(v), 46, str(v).replace("-", "−"), 16, c, v == -3, "middle")
    for i, (label, _, t) in enumerate(methods):
        y = 67 + i*41
        lo, hi = t["ci_pp"]
        c = TEAL if lo > -3 else RUST
        s.label(8, y+6, label, 18, INK, t is main)
        s.rect(184, y-8, 124*t["speedup"]/13, 16, TEAL if t is main else BLUE, 2)
        s.label(380, y+6, f'{t["speedup"]:.2f}×', 17, INK, True, "end")
        s.label(430, y+6, f'{t["success"]}/96', 17, INK, False, "middle")
        s.line(x(lo), y, x(hi), y, c, 4)
        for v in (lo, hi):
            s.line(x(v), y-7, x(v), y+7, c, 2.5)
        s.point(x(t["delta_pp"]), y, 7, c)
        s.label(887, y+6, f"{lo:.2f}".replace("-", "−"), 18, c, True, "end")
    s.save("selection")


def flow():
    s = SVG(226, "Wide-first policy · paths taken in the paired run with full CEM")
    for i, (title, desc) in enumerate([("Wide search", "300 per round · top 10"),
                                         ("Correlated search", "150 per round · top 5"),
                                         ("Wide restart", "5 more rounds")]):
        x, g, c = i*318, groups[i], palette[i]
        s.rect(x, 2, 264, 86, PALE, 7)
        s.label(x+132, 28, title, 19, INK, True, "middle")
        s.label(x+132, 53, desc, 17, MUTED, False, "middle")
        s.label(x+132, 76, "+ Adam refinement", 16, MUTED, False, "middle")
        if i < 2:
            s.arrow(x+269, 49, x+313)
            s.label(x+290, 36, sum(map(len, groups[i+1:])), 18, INK, True, "middle")
        s.line(x+132, 88, x+132, 122, c)
        s.point(x+132, 122, 4, c)
        s.rect(x, 127, 264, 96, (MINT, "#e5eef9", "#fceee7")[i], 7)
        s.label(x+132, 154, f"{len(g)} finish here", 20, c, True, "middle")
        s.label(x+132, 182, f"{sum(map(ok, g))} solved  /  {len(g)}", 18, INK, False, "middle")
        s.label(x+132, 207, f"{stats.median(map(time, g)):.2f} s median", 17, INK, False, "middle")
    s.save("paths")


def paired_plot():
    s = SVG(320, "One vertical segment per episode, ordered by wide-first latency")
    xx = lambda i: 61 + i*8.6
    yy = lambda t: 240 - 12.5*t
    s.label(6, 20, "Seconds per plan", 17, INK, True)
    for j, (name, c) in enumerate(zip(("Direct", "After proposal", "After restart", "Full CEM"), (*palette, MUTED))):
        x = (225, 353, 535, 717)[j]
        s.point(x, 15, 6, c)
        s.label(x+13, 21, name, 16, c, True)
    for t in (0, 4, 8, 12, 16):
        s.line(47, yy(t), 894, yy(t), GRID, 1.5)
        s.label(36, yy(t)+6, t, 16, MUTED, False, "end")
    ordered = sorted(episodes, key=lambda pair: time(pair[1]))
    for i, (a, b) in enumerate(ordered):
        x, ya, yb = xx(i), yy(time(a)), yy(time(b))
        s.line(x, ya, x, yb, GRID, 1.8)
        s.point(x, ya, 3.8, MUTED)
        s.point(x, yb, 4, palette[branch(b)])
        delta = int(ok(b))-int(ok(a))
        if delta:
            s.rect(x-3.8, 250 if delta == 1 else 269, 7.6, 14, TEAL if delta == 1 else RUST)
    s.label(9, 262, "+10", 16, TEAL, True)
    s.label(9, 282, "−6", 16, RUST, True)
    s.label(54, 309, "Fastest", 16, MUTED)
    s.label(450, 309, "96 episodes ordered by wide-first time", 17, INK, True, "middle")
    s.label(890, 309, "Slowest", 16, MUTED, False, "end")
    s.save("paired")


def task():
    s = SVG(159, "Illustration of the Push-T goal and candidate scoring")
    s.rect(0, 0, 203, 158, PALE, 8)
    for x, y, c in ((109, 13, "#a2dad1"), (45, 70, BLUE)):
        s.rect(x, y, 77, 22, c)
        s.rect(x+27, y+20, 23, 55, c)
    s.point(26, 127, 13, INK)
    s.label(15, 33, "Goal", 18, TEAL, True)
    s.line(65, 27, 105, 27, TEAL)
    s.label(246, 30, "One candidate plan", 20, INK, True)
    s.label(246, 58, "6 prediction steps, each with 5 actions", 17, MUTED)
    for step in range(6):
        x = 246 + 61*step
        for act in range(5):
            s.rect(x+10*act, 78, 8, 29, (TEAL, BLUE)[step%2], 1)
        s.label(x+23, 131, step+1, 16, MUTED, False, "middle")
    s.arrow(618, 91, 665)
    s.rect(683, 10, 217, 138, MINT, 7)
    for i, t in enumerate(("Frozen predictor", "Compare final", "features to goal", "Rank plans")):
        s.label(791, (42, 72, 94, 127)[i], t, 18, TEAL if i in (0, 3) else INK, i in (0, 3), "middle")
    s.save("task")


def development():
    s = SVG(205, "CEM rounds saved relative to v3.1 on development episodes")
    with (DATA/"episodes.csv").open() as fp:
        runs = {(r["run"], r["arm"], int(r["ep_id"])): int(r["cem_iters"]) for r in csv.DictReader(fp) if r["run"].endswith("_elite21")}
    for j, name in enumerate(("dino_elite21", "jepa_elite21")):
        c, y = (TEAL, BLUE)[j], 78 + j*85
        gaps = [runs[name, "v31", i] - runs[name, "elite", i] for i in range(21)]
        s.label(3, y-35, ("DINO-WM", "JEPA-WM")[j], 18, c, True)
        s.label(3, y-9, f"−{sum(gaps)} rounds", 17, MUTED)
        s.line(135, y, 891, y)
        for i, val in enumerate(gaps):
            x = 154+i*36
            if val:
                s.rect(x-12, y-val*10, 24, val*10, c, 2)
                s.label(x, y-val*10-5, val, 15, c, True, "middle")
            else:
                s.point(x, y, 3, MUTED)
            if j:
                s.label(x, 191, i, 16, MUTED, False, "middle")
    s.label(3, 191, "Episode ID", 16, MUTED)
    s.save("rounds")


def width():
    s = SVG(184, "Number of successes at half width, and speed relative to v3.1")
    s.label(3, 20, "150 samples", 17, INK, True)
    s.label(3, 43, "per round", 17, INK, True)
    for i, title in enumerate(("Keep ten", "Keep five")):
        x = 225 + i*342
        s.label(x, 22, title, 18, INK, True)
        s.label(x+302, 22, "vs. v3.1", 16, MUTED, False, "end")
        for j, name in enumerate((("thin", "corr10"), ("half", "corr5"))[i]):
            t, _ = pairs("width", name, "v31")
            y = 61 + j*60
            if not i:
                s.label(3, y+6, ("Independent", "Correlated")[j], 18, INK)
            s.rect(x, y-10, 210, 20, PALE)
            s.rect(x, y-10, 10*t["success"], 20, (BLUE, TEAL)[j])
            s.label(x+10*t["success"]-7, y+6, str(t["success"]), 16, "white", True, "end")
            s.line(x+10*t["ref_success"], y-17, x+10*t["ref_success"], y+17, INK, 3)
            s.label(x+302, y+6, f'{t["speedup"]:.2f}×', 18, INK, True, "end")
    s.label(225, 172, "Bar length = episodes solved out of 21.    Vertical mark = v3.1 (18).", 17, MUTED)
    s.save("width")


def covariance():
    s = SVG(208, "Correlation of five consecutive proposals for one action coordinate")
    for j, rho in enumerate((0, 0.5, 1)):
        x = 8+305*j
        s.label(x, 25, ("Independent", "Correlated", "Held")[j], 19, INK, True)
        for row in range(5):
            for col in range(5):
                c = TEAL if row == col else (PALE, "#82c8bc", TEAL)[j]
                s.rect(x+col*28, 46+row*28, 26, 26, c, 2)
        s.label(x+160, 74, "Pairwise", 16, MUTED)
        s.label(x+160, 99, f"ρ = {rho:.1f}", 20, INK, True)
        s.label(x+160, 145, "Var(mean)", 16, MUTED)
        s.label(x+160, 171, f"{(1+4*rho)/5:.1f}", 20, INK, True)
    s.save("correlation")


def retries():
    s = SVG(211, "What fraction of episodes and total time involved a retry?")
    for x, text in [(3, "Small first"), (214, "Episodes with retry"), (559, "Time in retry episodes")]:
        s.label(x, 21, text, 17, INK, True)
    for j, (stem, name) in enumerate((("confirm", "relative"), ("confirm", "guarded"),
                                       ("repeat", "relative"), ("repeat", "guarded"))):
        t, pairs_ = pairs(stem, name)
        retry = [b for _, b in pairs_ if b["did_retry"] == "True"]
        y = 54 + 43*j
        s.label(3, y+6, f'Seed {j//2+1} · {("relative", "fixed")[j%2]}', 17, INK)
        values = [len(retry)/len(pairs_), sum(map(time, retry))/t["sum_s"]]
        for x, pct, c in zip((214, 559), values, (BLUE, RUST)):
            s.rect(x, y-9, 232, 18, PALE, 2)
            s.rect(x, y-9, 232*pct, 18, c, 2)
            s.label(x+247, y+6, f"{100*pct:.1f}%", 17, c, True)
    s.save("retry-share")


for make in (comparison, flow, paired_plot, task, development, width, covariance, retries):
    make()


def dashboard():
    """Replace only the lead section, preserving the existing archive and controls."""
    page = DATA / "dashboard.html"
    if not page.exists():
        return
    html = page.read_text()
    start = html.index('<div class="wrap">') + len('<div class="wrap">')
    end = html.index('<div class="wm-switch">', start)
    seed1 = []
    for _, label, t in methods:
        speed = t["speedup"]
        lo, hi = t["ci_pp"]
        pos = lambda v: 100*(v+8)/20
        color = TEAL if lo > -3 else RUST
        mark = " chosen" if t is main else ""
        lower = f"{lo:.2f}".replace("-", "−")
        seed1.append(f"""<div class="wf-row{mark}" style="--wf-ci:{color}">
          <span>{label}</span>
          <span class="wf-speed"><i style="width:{100*speed/13:.3f}%"></i><b>{speed:.2f}×</b></span>
          <span class="wf-ci" role="img" aria-label="成功 {t['success']} 局，成功率差 {t['delta_pp']:.2f}，95% 区间 {lo:.2f} 至 {hi:.2f} 个百分点">
            <i style="left:{pos(lo):.3f}%;width:{pos(hi)-pos(lo):.3f}%"></i>
            <b style="left:{pos(t['delta_pp']):.3f}%"></b>
          </span>
          <strong>{lower}</strong></div>""")
    cases = []
    def metrics(r):
        return [time(r), float(r["pos_diff"]), float(r["angle_diff_deg"]), ok(r)]
    for a, b in episodes:
        cases.append(dict(id=int(a["ep_id"]), traj=int(a["traj_id"]), offset=int(a["offset"]),
                          ref=metrics(a), cand=metrics(b), branch=branch(b)))
    segments = []
    for i, g in enumerate(groups):
        label = ("直接返回", "补采样后返回", "仍需重启")[i]
        segments.append(f"""<div style="--path:{palette[i]}">
        <b>{len(g)} <small>局</small></b><strong>{label}</strong>
        <span>{stats.median(map(time,g)):.2f} 秒</span><span>成功 {sum(map(ok,g))} 局</span></div>""")
    template = (HERE / "planning_view.html").read_text()
    changes = {"@@METHODS@@": "".join(seed1), "@@PATHS@@": "".join(segments),
               "@@CASES@@": json.dumps(cases, separators=(",", ":"))}
    for key, value in changes.items():
        assert template.count(key) == 1
        template = template.replace(key, value)
    html = html[:start] + template + html[end:]
    html = html.replace('<section class="paper-hero">', '<section class="paper-hero" id="wf-history">', 1)
    assert "@@" not in template
    page.write_text(html)


dashboard()
