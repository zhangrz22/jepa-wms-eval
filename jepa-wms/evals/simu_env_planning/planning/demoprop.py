"""Push-T demonstration windows, arXiv 2611.25347 Eq. 2."""
import time
from pathlib import Path

import torch


def key(x, y, velocity=False):
    if velocity:
        return torch.cat((0.25 * x[..., :2], y[..., :2] - x[..., :2], 0.5 * x[..., 2:], 0.5 * y[..., 2:]), -1)
    return torch.cat((0.25 * x, y - x), -1)


class DemoIndex:
    def __init__(self, device, task, dset):
        start = time.perf_counter()
        push = task.startswith("pusht")
        maze = task.startswith("maze")
        self.velocity = push or maze
        train = dset
        if push:
            from app.plan_common.datasets.pusht_dset import PushTDataset
            from src.utils.cluster import dataset_paths

            train = PushTDataset(data_path=Path(dataset_paths()["PushT"]) / "train")
        actions = train.actions.float()
        # Public Wall and MetaWorld demonstrations are used in full for simulator goals.
        # PointMaze is a local extension. Exclude the validation trajectory indices.
        lengths = torch.full((len(actions),), actions.shape[1]) if task.startswith("wall") else (
            torch.as_tensor(train.seq_lengths).flatten().long().clone()
        )
        if maze:
            lengths[dset.indices] = 0
        offsets = torch.arange(0, actions.size(1), 2)
        traj, col = torch.where(offsets[None, :] + 30 < lengths[:, None])
        t = offsets[col]
        positions = train.proprios.float() * train.proprio_std + train.proprio_mean
        self.keys = key(positions[traj, t], positions[traj, t + 30], self.velocity).float().to(device)
        self.windows = actions[traj[:, None], t[:, None] + torch.arange(30)].reshape(len(t), 6, -1).to(device)
        self.dim = positions.shape[-1]
        expected = 893345 if push else 19200 if task.startswith("wall") else 441000 if task.startswith("mw-") else None
        if len(t) < 100 or (expected and len(t) != expected):
            raise ValueError(f"Unexpected {task} index size: {len(t)} (expected {expected})")
        if self.keys.is_cuda:
            torch.cuda.synchronize()
        print(f"DemoProp {task} windows={len(t)} build_s={time.perf_counter()-start:.3f}", flush=True)

    def retrieve(self, obs, goal, count=100):
        x, y = [v.reshape(-1, self.dim)[-1].to(self.keys) for v in (obs, goal)]
        distances = (self.keys - key(x, y, self.velocity)).square().sum(-1)
        idx = distances.topk(count, largest=False).indices
        return self.windows[idx].transpose(0, 1).contiguous()
