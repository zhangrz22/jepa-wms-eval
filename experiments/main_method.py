"""Resolve the current strong reference before scheduling or logging a comparison."""

MW_TASKS = {"mw_reach_ep48": "reach", "mw_reach_wall_ep48": "reach-wall"}
PUSHT_METHOD = {"dino-wm": "spectral300", "jepa-wm": "spectral150"}


def resolve_arms(arms, model, split):
    if "main" not in arms:
        return list(arms)
    method = "guide_spectral" if split in MW_TASKS else PUSHT_METHOD[model]
    return [method if arm == "main" else arm for arm in arms]
