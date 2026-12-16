"""Estimate spectral enrichment among low-cost innovations without extra rollouts."""
import torch
from research.adaptive_spectrum.spectrum import normalize, prior


def update(raw, scores, power, k, permutation=None):
    # Work in white coordinates to avoid counting the current spectrum twice.
    # Slot zero was replaced by the mean and has no random innovation.
    h, count, width = raw.shape
    n = 5 * h
    x = raw[:, 1:].transpose(0, 1).reshape(count - 1, n, width // 5)
    energy = torch.fft.rfft(x, dim=1).abs().square().sum(-1)
    ranks = scores[1:] if permutation is None else scores[1:][permutation]
    elite = energy.index_select(0, ranks.topk(k, largest=False).indices)
    ratio = ((elite.mean(0) + 1e-8) / (energy.mean(0) + 1e-8)).clamp(0.5, 2)
    target = normalize(prior(n, raw.device) * ratio, n)
    return torch.lerp(power, target, 0.5)
