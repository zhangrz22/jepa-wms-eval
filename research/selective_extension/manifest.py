"""Generate disjoint planner-development and confirmation segments."""
import json
import pickle
import random
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[1]
used = set()


def collect(x):
    if isinstance(x, list):
        for item in x:
            collect(item)
    if isinstance(x, dict):
        if "trajectory_id" in x:
            used.add(x["trajectory_id"])
        for item in x.values():
            collect(item)


for p in [*root.glob("research/**/*.json"), *root.parent.glob("logs/pusht_dev/recovery01/*manifest*.json"),
          *root.parent.glob("jepa-wms/configs/local/pusht*.json")]:
    if p.parent != here:
        collect(json.loads(p.read_text()))
with (root.parent / "datasets/pusht_noise/train/seq_lengths.pkl").open("rb") as f:
    lengths = pickle.load(f)
rng = random.Random(816103)
ids = rng.sample([i for i, n in enumerate(lengths) if n >= 31 and i not in used], 132)
for group, subset in [("development", ids[:36]), ("confirmation", ids[36:])]:
    rows = [dict(task_id=i, trajectory_id=t, offset=rng.randrange(int(lengths[t])-30),
                 planning_seed=900000+t, environment_seed=940000+t) for i,t in enumerate(subset)]
    (here / (group+".json")).write_text(json.dumps(rows, indent=2)+"\n")
