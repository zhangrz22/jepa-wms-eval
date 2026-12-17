"""Check the manuscript against the printed audit, matching by method."""
import re
import sys
from pathlib import Path

p = Path(__file__).resolve().parents[2] / "docs/ICML_DRAFT.md"
s = p.read_text()
for x in re.findall(r'\]\(([^)]+)\)', s):
    if not x.startswith('http'):
        assert (p.parent/x).exists(), x
assert s.count('$$') % 2 == 0
tables = []
for lines in s.split('\n\n'):
    if lines.startswith('|'):
        t = [[c.strip() for c in line.split('|')[1:-1]] for line in lines.splitlines()]
        assert len(set(map(len,t))) == 1, t
        tables.append(t[2:])
assert list(map(len,tables)) == [8,6,4,8,6,10,6]
audit = Path(sys.argv[1]).read_text().splitlines()
raw = [l.split('|')[2:-1] for l in audit if l.startswith('|')]
assert len(raw) == 10
names = ["CEM-Opt", "Spectral", "iCEM", "MPPI", "GradCEM", "Hybrid", "Short", "Fixed"]
for i,line in enumerate(raw):
    for name,c in zip(names,line):
        if i < 6:
            win,tail = c.strip().split('/')
            for table,value in [(tables[0],win),(tables[3],tail)]:
                assert next(r for r in table if r[0] == name)[i+1] == value, (i,name,value)
        else:
            assert next(r for r in tables[4] if r[0].split()[0] == name)[i-5] == c.strip()
diagnostics = [l.split('GiB ')[1].split() for l in audit if 'liumq3090 R,' in l]
assert len(diagnostics) == 6
for row,vals in zip(tables[1],diagnostics):
    assert [float(c.replace(',','')) for c in row[1:7]+row[8:]] == list(map(float, vals))
print('Verified 72 benchmark cells, work counters and relative links.')

supplement = p.with_name("BASELINE_SUPPLEMENT.md").read_text()
entries = {}
for section in supplement.split("\n## ")[1:]:
    method = section.splitlines()[0]
    entries[method] = {}
    for line in section.splitlines():
        if not line.startswith("| ") or line.startswith("| 任务"):
            continue
        task, status, count, rate, avg, calls, latency, run = [v.strip() for v in line.strip("|").split("|")]
        if status in ("完成", "中断"):
            wins, n = map(int, count.split("/"))
            target = 48 if task.startswith("Reach") else 96
            assert 0 <= wins <= n <= target and (n == target) == (status == "完成")
            assert rate == f"{wins/n:.2%}"
            if method != "Original CEM":
                assert int(calls) == n * (7 if target == 48 else 1)
            entries[method][task] = count + " · " + (avg if method == "Original CEM" else latency)
        else:
            entries[method][task] = "—"
    assert len(entries[method]) == 10
for table, methods in zip(tables[5:], [("Original CEM", "COSTGRAD", "DemoProp-Restrict"), ("GRASP", "DemoProp-Warm")]):
    for task, *cells in table:
        assert cells == [entries[m][task] for m in methods], task
print("Verified Appendix D against the supplementary records.")
