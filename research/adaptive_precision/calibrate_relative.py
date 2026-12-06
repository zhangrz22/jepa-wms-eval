"""Calibrate a rank-inversion margin on training pools only."""
import argparse
import json
from pathlib import Path

import numpy as np


def main(root):
    largest=0.
    for i in range(24):
        for r in (1,5,10,16):
            with np.load(root/"calibration"/f"scores_{i}_{r}.npz") as f:
                order=f["approx"].argsort()
                a,b=f["approx"][order],f["exact"][order]
            scale=max(float(a[29]-a[0]),1e-8)
            for j in range(10):
                flips=(b[j+1:]<b[j])
                if flips.any():
                    largest=max(largest,float(np.max(a[j+1:][flips]-a[j]))/scale)
    (root/"relative.json").write_text(json.dumps({"multiplier":largest/2,"pools":96})+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);main(p.parse_args().root)
