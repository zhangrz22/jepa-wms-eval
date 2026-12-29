"""Read-only diagnostics. Run from the repository root."""
import json
import math
import os
import statistics as st
from pathlib import Path

import torch


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def analyze(split, actions):
    folder = Path("results/2026-12-14/evidence/wide") / split
    rows = [r for f in sorted(folder.glob("plans*.jsonl")) for r in read(f)]
    assert len(rows) == len({r["ep_id"] for r in rows}) == 96
    x = torch.stack([actions[r["traj_id"], r["offset"]:r["offset"] + 30] for r in rows])
    energy = torch.fft.fft(x - x.mean(1, keepdim=True), dim=1).abs().square().sum(-1)
    print(split, "source trajectories", len({r["traj_id"] for r in rows}))
    for k in (1, 3):
        share = (energy[:, 1:k+1].sum(1) + energy[:, -k:].sum(1)) / energy.sum(1)
        print("first", k, "non-DC frequencies, mean share", share.mean().item())

    arms = {k: [r["results"][k] for r in rows] for k in rows[0]["results"]}
    for k in ("quick3", "spectral300", "wide_no_gate", "wide_no_adam", "wide_adam_only", "wide_no_restart"):
        a = arms[k]
        print(k, "wins, early elite exits, restarts, mean first-pass rounds, median first cost",
              sum(x["success"] for x in a), sum(x["elite_handoff"] for x in a),
              sum(x["did_restart"] for x in a), st.mean(x["cem_iters"] - 5*x["did_restart"] for x in a),
              st.median(x["iter0_min_cost"] for x in a))
    for u, v in [("quick3", "spectral300"), ("wide_no_gate", "spectral300"),
                 ("wide_no_adam", "wide_adam_only"), ("wide_no_restart", "spectral300")]:
        pairs = list(zip(arms[u], arms[v]))
        if u == "wide_no_adam":
            assert all(a["cem_best_cost"] == b["cem_best_cost"] for a, b in pairs)
        print(u, "->", v, "lower initial cost, recovered, lost, aggregate time saved",
              sum(b["iter0_min_cost"] < a["iter0_min_cost"] for a,b in pairs),
              sum(b["success"] > a["success"] for a,b in pairs),
              sum(b["success"] < a["success"] for a,b in pairs),
              1 - sum(x["act_time_s"] for x in arms[v]) / sum(x["act_time_s"] for x in arms[u]))
        if u == "wide_no_gate":
            sub = [(a,b) for a,b in pairs if b["elite_handoff"]]
            for arm in zip(*sub):
                print("triggered subset: n, wins, candidates, seconds", len(arm), sum(x["success"] for x in arm),
                      sum(x["total_candidates"] for x in arm), sum(x["act_time_s"] for x in arm))


if __name__ == "__main__":
    torch.set_num_threads(2)
    raw = torch.load(Path(os.getenv("JEPAWM_DSET", "datasets")) / "pusht_noise/val/rel_actions.pth", map_location="cpu", weights_only=True).double()
    actions = (raw / 100 - torch.tensor([-.0087, .0068])) / torch.tensor([.2019, .2002])
    for split in ("val96_seed1_r8", "main96"):
        analyze(split, actions)
    root = Path(os.getenv("SPAR_FP32_RECORDS", "logs/fp32-v1"))
    if not root.is_dir():
        print("Skipping optional 3090 records. Set SPAR_FP32_RECORDS to include them.")
    for f in sorted(root.glob("*pusht*/**/planning-0.jsonl")):
        a = [x for x in read(f) if "plan_s" in x]
        assert len(a) == 96
        print(f.relative_to(root).parts[0], "restarts, mean candidates, first-pass rounds, prediction steps",
              sum(x["did_restart"] for x in a), st.mean(x["total_candidates"] for x in a),
              st.mean(x["cem_iters"] - 5*x["did_restart"] for x in a), st.mean(x["total_pred_steps"] for x in a))
    w = [1/max(1, min(k, 30-k))**2 for k in range(30)]
    print("DC and first pair, lag-one correlation, displacement variance ratio",
          3/sum(w), sum(a*math.cos(2*math.pi*k/30) for k,a in enumerate(w))/sum(w), 30/sum(w))
