"""Rebuild all study outputs as soon as their raw pairs are complete."""
import sys
import time
import subprocess
from pathlib import Path
from study import HERE
root=Path(sys.argv[1]).resolve()
def count(path):
    return sum(len(list((path/k).glob("*/*.json"))) for k in ("pt","jepa","maze"))
def run(script,path):
    subprocess.run([sys.executable,str(HERE/script),str(path)],check=True)
while count(root)<360:time.sleep(12)
run("analyze.py",root);run("replay.py",root);run("describe.py",root)
print("development analyzed",flush=True)
while count(root/"validation")<546:time.sleep(12)
run("validation_stats.py",root/"validation");run("validate_report.py",root/"validation")
print("validation analyzed",flush=True)
