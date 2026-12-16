"""Physical-time power spectra for packed CEM innovations."""
import torch


def normalize(power, n):
    energy = 2 * power.sum() - power[0]
    if n % 2 == 0:
        energy = energy - power[-1]
    return power * (n / energy.clamp_min(1e-20))


def prior(n, device):
    return normalize(torch.fft.rfftfreq(n, device=device).clamp_min(1 / n).pow(-2), n)


def adaptive(gradient, mix=0.5):
    n = gradient.shape[0] * 5
    base = prior(n, gradient.device)
    g = gradient.detach().reshape(n, -1)
    power = torch.fft.rfft(g, dim=0).abs().square().sum(1)
    target = torch.where(power.sum() > 1e-20, normalize(power, n), base)
    return torch.lerp(base, target, mix)


def sample(raw, power):
    h, count, width = raw.shape
    x = raw.transpose(0, 1).reshape(count, h * 5, -1)
    y = torch.fft.rfft(x, dim=1) * power.sqrt()[None, :, None]
    return torch.fft.irfft(y, n=h * 5, dim=1).reshape(count, h, width).transpose(0, 1)


def keep_dc(power, n):
    """Redistribute only nonconstant modes, preserving total power and prior DC."""
    base = prior(n, power.device)
    scaled = power[1:] * ((n - base[0]) / (n - power[0]).clamp_min(1e-8))
    return torch.cat([base[:1], scaled])
