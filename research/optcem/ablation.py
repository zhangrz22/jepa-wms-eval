"""Five-round controls for the 3090 evaluation."""
import json
from pathlib import Path

ARMS = ("fixed-hybrid", "spectral-short")


def configure(cfg, method, model, *, reach_wall=False):
    width = {"dino-wm": 300, "jepa-wm": 150}[model]
    preset = "guide_spectral" if reach_wall else f"spectral{width}"
    spec = json.loads((Path(__file__).resolve().parents[2] / "experiments/configs" / f"{preset}.json").read_text())
    spec.update(dtype="fp32", fp8_cem=False, restart_fp8_cem=False)
    cfg["optcem"]["arm"] = method
    if method == "fixed-hybrid":
        spec.update(cem_iters_min=5, cem_iters_max=5, handoff_elite_ratio=None,
                    handoff_std=None, handoff_rel_imp=None, restart_plateau_ratio=0.45,
                    restart_cem_iters=5, restart_adam_steps=10)
        cfg["optcem"]["hybrid"] = spec
    elif method == "spectral-short":
        width = spec["cem_samples"]
        cfg["planner"].update(iterations=5, num_samples=width, num_elites=width//30)
        cfg["optcem"]["spectral_frames"] = 5
    else:
        raise ValueError(method)
