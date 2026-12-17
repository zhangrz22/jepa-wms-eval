"""Compare guided Reach-Wall planners on matching episode indices."""
import json
from pathlib import Path
from statistics import median, quantiles

base = Path('/data3/zhangrongzhou/world-model')
root = base / 'reach-icem150-v1'


def episodes(folder, initial):
    files = list(folder.rglob('planning-0.jsonl'))
    assert len(files) == 1
    calls, wins = [], []
    for line in files[0].read_text().splitlines(keepends=True):
        if not line.endswith('\n'):
            continue
        row = json.loads(line)
        if 'plan_s' in row:
            assert row['guide'] and row['plan_s'] > 0
            if initial:
                count = initial
                expected = []
                for _ in range(16):
                    expected.append(count)
                    count = max(20, int(count / 1.35))
                if len(calls) % 7:
                    expected[0] += 3
                assert row['counts'] == expected, row['counts']
            calls.append(row['plan_s'])
        if 'episode' in row:
            assert row['episode'] == len(wins) and len(calls) == 7*(len(wins)+1)
            wins.append(int(row['success']))
    return wins, calls


for model, version in [('dino-wm', 'reach-guide-dino-v1'), ('jepa-wm', 'reach-guide-v1')]:
    group = [episodes(root/model, 150), episodes(base/version/'icem', 240),
             episodes(base/'liumq3090'/'fp32-v1'/f'liumq3090_reach-wall_{model}', None)]
    n = min(len(w) for w, _ in group)
    print(model, n, 'episodes;', len(group[0][1]), 'calls')
    if n:
        for label, (wins, times) in zip(['iCEM150', 'iCEM240', 'SPAR'], group):
            t = times[:7*n]
            print(label, sum(wins[:n]), round(median(t), 2), round(quantiles(t, n=100, method='inclusive')[94], 2))
