"""Five-round controls for the open-loop 3090 evaluation."""
import json
from pathlib import Path

ARMS = ("fixed-hybrid", "spectral-short")


def configure(cfg, method, model):
    width = {"dino-wm": 300, "jepa-wm": 150}[model]
    spec = json.loads((Path(__file__).resolve().parents[2] / f"experiments/configs/spectral{width}.json").read_text())
    spec.update(dtype="fp32", fp8_cem=False, restart_fp8_cem=False)
    cfg["optcem"]["arm"] = method
    if method == "fixed-hybrid":
        spec.update(cem_iters_min=5, cem_iters_max=5, handoff_elite_ratio=None,
                    handoff_std=None, handoff_rel_imp=None)
        cfg["optcem"]["hybrid"] = spec
    elif method == "spectral-short":
        cfg["planner"].update(iterations=5, num_samples=width, num_elites=width//30)
        cfg["optcem"]["spectral_frames"] = 5
    else:
        raise ValueError(method)
