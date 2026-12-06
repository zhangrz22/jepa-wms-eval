import json,pickle,random
from pathlib import Path
def generate(workspace):
    hist=workspace/"logs/pusht_dev/recovery01"
    used=set()
    for path in [hist/"manifest.json",hist/"schedule/manifest.json",workspace/"jepa-wms/configs/local/pusht_development.json"]:
        used.update(t["trajectory_id"] for t in json.loads(path.read_text())["tasks"])
    lengths=pickle.loads((workspace/"datasets/pusht_noise/train/seq_lengths.pkl").read_bytes())
    rng=random.Random(20261209)
    ids=rng.sample([i for i,n in enumerate(lengths) if n>=31 and i not in used],20)
    return [dict(task_id=j,trajectory_id=i,offset=rng.randrange(int(lengths[i])-30),
                 planning_seed=111000+j,environment_seed=113000+j) for j,i in enumerate(ids)]
if __name__=="__main__":
    root=Path(__file__).resolve().parents[3]
    (Path(__file__).parent/"tasks.json").write_text(json.dumps(generate(root),indent=2))
