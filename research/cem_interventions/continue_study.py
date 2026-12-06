"""Complete any pending development arms then run held-out transfer on each card."""
import os,json,sys,time,subprocess,concurrent.futures
from pathlib import Path
from study import HERE,ARMS,WINDOWS,SETS
out=Path(sys.argv[1]).resolve()
cards=json.loads((out/"assignment.json").read_text())
def done_dev(slot):
    return all((out/k/m/f"{i}.json").exists() for k in SETS for m in ARMS+(WINDOWS if k=="pt" else [])
            for i in range(slot,20 if k=="pt" else 10,len(cards)))
def worker(slot):
    card=cards[slot]
    env=os.environ.copy()
    devices=env.get("INTERVENTION_RENDER_DEVICES", "").split(",")
    if devices != [""]:
        env["INTERVENTION_RENDER_DEVICE"]=str(int(devices[card % len(devices)]))
    def launch(stage):
        from pusht_gpu_utils import probe
        while not next(g for g in probe()["gpus"] if g["index"]==card)["idle"]:
            time.sleep(5)
        folder=out if stage=="development" else out/"validation"
        folder.mkdir(exist_ok=True)
        with (folder/f"continuation_{card}.log").open("a") as f:
            return subprocess.run([sys.executable,"-u",str(HERE/"study.py"),"--gpu",str(card),"--slot",str(slot),
                "--slots",str(len(cards)),"--output",str(folder),"--stage",stage],env=env,stdout=f,stderr=subprocess.STDOUT).returncode
    while not done_dev(slot):
        log=(out/f"gpu{card}.log").read_text()
        if log.rstrip().endswith("RuntimeError: Failed to initialize OpenGL"):
            if launch("development"):raise RuntimeError(f"development resume GPU {card}")
        elif "Traceback" in log[-1800:]:
            raise RuntimeError(f"development GPU {card}: {log[-300:]}")
        else:time.sleep(15)
    if launch("validation"):raise RuntimeError(f"validation GPU {card}")
    return card
with concurrent.futures.ThreadPoolExecutor(len(cards)) as e:
    for f in concurrent.futures.as_completed([e.submit(worker,i) for i in range(len(cards))]):
        print("completed",f.result(),flush=True)
