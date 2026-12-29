"""Spectral proposals in physical time and their packed-action adapter."""
import torch


def temporal_noise(raw, *, white=False, filter_spectrum=None):
    """Color [candidate, physical step, coordinate] innovations with unit marginal variance."""
    steps = raw.shape[1]
    freq = torch.fft.rfftfreq(steps, device=raw.device).clamp_min(1 / steps)
    weights = torch.ones_like(freq) if white else freq.pow(-1.)
    if filter_spectrum is not None:
        weights = filter_spectrum(weights, freq)
    energy = weights[0]**2 + weights[-1]**2 + 2 * (weights[1:-1]**2).sum()
    if steps % 2:
        energy += weights[-1]**2
    spectrum = torch.fft.rfft(raw, dim=1) * weights[None, :, None]
    return torch.fft.irfft(spectrum, n=steps, dim=1) * (steps / energy).sqrt()


def spectral_noise(raw):
    """Apply the hybrid planner's spectrum over physical time, never across candidates."""
    horizon, count, width = raw.shape
    if width % 5:
        raise ValueError("Expected five physical actions per model step")
    physical = raw.transpose(0, 1).reshape(count, horizon * 5, -1)
    return temporal_noise(physical).reshape(count, horizon, width).transpose(0, 1)
