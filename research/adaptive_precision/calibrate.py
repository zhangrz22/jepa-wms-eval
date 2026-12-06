import argparse
import json
from pathlib import Path

import numpy as np


def calibrate(root):
    ratios=[]
    for i in range(24):
        for r in (1,5,10,16):
            with np.load(root/"calibration"/f"scores_{i}_{r}.npz") as d:
                approx,exact=d["approx"],d["exact"]
            ix=np.argsort(approx)[:30]
            delta=approx[ix]-exact[ix]
            ratios.append(float(np.max(np.abs(delta-np.median(delta)))/max(float(np.ptp(approx[ix])),1e-8)))
    (root/"rule.json").write_text(json.dumps(dict(multiplier=float(np.quantile(ratios,.99)),pools=len(ratios)))+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);calibrate(p.parse_args().root)
