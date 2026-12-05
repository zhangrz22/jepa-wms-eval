"""Score all actions in a low-dimensional space, then run exact world-model queries."""
import numpy as np
import torch
from scipy.fft import dct


def compress(pool, method, projection):
    if method == "projection":
        return pool @ projection
    sequence = pool.reshape(len(pool), 30, 2)
    if method == "dc_only":
        return sequence.mean(axis=1)
    return dct(sequence, type=2, norm="ortho", axis=1)[:, :3].reshape(len(pool), 6)


def predict(pool, history, method, projection):
    current = compress(pool, method, projection)
    center, scale = current[0], current.std(axis=0).clip(min=1e-6)
    past = np.vstack([compress(x, method, projection) for x, _ in history])
    past = (past - center) / scale
    targets = np.concatenate([y for _, y in history])
    a, b = np.triu_indices(current.shape[1])

    def features(x):
        return np.column_stack((x, x[:, a] * x[:, b]))

    design = features(past)
    weights = 1 / (1 + (past ** 2).mean(axis=1)) ** 2
    average = np.average(design, axis=0, weights=weights)
    target_average = np.average(targets, weights=weights)
    design -= average
    gram = (design.T * weights) @ design
    gram.flat[::len(gram) + 1] += .035 * max(float(gram.trace()) / len(gram), 1e-9)
    coefficients = np.linalg.solve(gram, (design.T * weights) @ (targets - target_average))
    return (features((current - center) / scale) - average) @ coefficients


def install(planner, method, seed):
    """Install once per independent planning task. The first round scores all candidates."""
    if method == "dense":
        return
    if method not in {"random", "anchor", "dct", "dc_only", "projection", "history_dct",
                      "early_dc", "late_dc", "early_random", "late_random", "uniform140"}:
        raise ValueError(method)
    rng = np.random.default_rng(seed)
    projection = np.linalg.qr(np.random.default_rng(90210).normal(size=(60, 6)))[0]
    history = []
    iteration = 0
    exact = planner.cost_function

    def score(pool, initial):
        nonlocal iteration
        iteration += 1
        x = pool.transpose(0, 1).reshape(pool.shape[1], -1).cpu().numpy()
        if x.shape != (300, 60):
            raise ValueError("This experiment uses the released Push-T 300-candidate, 30-action protocol")

        def evaluate(indices):
            selected = torch.as_tensor(indices, device=pool.device)
            return exact(pool.index_select(1, selected), initial)

        if method == "uniform140":
            full = False
        elif method in {"early_dc", "early_random"}:
            full = iteration <= 10
        elif method in {"late_dc", "late_random"}:
            full = iteration == 1 or iteration > 21
        else:
            full = iteration == 1
        if full:
            result = exact(pool, initial)
            indices = np.arange(len(x))
        else:
            result = pool.new_full((len(x),), float("inf"))
            if method in {"random", "early_random", "late_random", "uniform140"}:
                budget = 140 if method == "uniform140" else 60
                indices = np.sort(rng.choice(len(x), budget, replace=False))
            elif method == "anchor":
                indices = np.sort(np.r_[0, rng.choice(np.arange(1, len(x)), 59, replace=False)])
            else:
                probe = np.sort(rng.choice(len(x), 30, replace=False))
                probe_cost = evaluate(probe)
                result[probe] = probe_cost
                observations = list(history)
                if method != "history_dct":
                    observations.append((x[probe], probe_cost.cpu().numpy()))
                representation = "dc_only" if method in {"early_dc", "late_dc"} else method
                estimate = predict(x, observations, representation, projection)
                estimate[probe] = np.inf
                indices = np.sort(np.argsort(estimate, kind="stable")[:30])
            result[indices] = evaluate(indices)
            if method not in {"random", "anchor", "early_random", "late_random", "uniform140"}:
                indices = np.sort(np.r_[indices, probe])
        history.append((x[indices].copy(), result.cpu().numpy()[indices].copy()))
        del history[:-3]
        return result

    planner.cost_function = score
