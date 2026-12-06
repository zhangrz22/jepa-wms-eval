import sys,os,json,subprocess
from study import HERE,probe
from pathlib import Path
out=Path(sys.argv[1]).resolve()
out.mkdir(parents=True,exist_ok=True)
assignment=out/"assignment.json"
if assignment.exists():
    cards=json.loads(assignment.read_text())
else:
    cards=[g["index"] for g in probe()["gpus"] if g["idle"] and g["name"].endswith("3090")]
    if not cards:raise RuntimeError("No idle 3090")
    assignment.write_text(json.dumps(cards))
for j,c in enumerate(cards):
    if sys.argv[2:] and str(j) not in sys.argv[2:]:continue
    with (out/f"gpu{c}.log").open("a") as log:
        env=os.environ.copy()
        devices=env.get("INTERVENTION_RENDER_DEVICES", "").split(",")
        if devices != [""]:
            env["INTERVENTION_RENDER_DEVICE"]=str(int(devices[c % len(devices)]))
        proc=subprocess.Popen([sys.executable,"-u",str(HERE/"study.py"),"--gpu",str(c),"--slot",str(j),
            "--slots",str(len(cards)),"--output",str(out)],env=env,stdout=log,stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,start_new_session=True)
        print(c,proc.pid)
