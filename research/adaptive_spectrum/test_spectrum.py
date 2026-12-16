import torch
from research.adaptive_spectrum.spectrum import adaptive, keep_dc, prior, sample
from research.cem_interventions.policies import temporal_noise


def test_power():
    for h in (1, 3, 6):
        n = 5*h
        raw = torch.randn(h, 16, 10)
        zero = torch.zeros(h, 1, 10)
        base = prior(n, raw.device)
        torch.testing.assert_close(adaptive(zero), base)
        g = torch.randn_like(zero)
        mixed = adaptive(g)
        ac = keep_dc(mixed, n)
        torch.testing.assert_close(ac[0], base[0])
        for p in (base, mixed, ac):
            assert (p >= 0).all()
            energy = 2 * p.sum() - p[0] - (0 if n % 2 else p[-1])
            torch.testing.assert_close(energy, torch.tensor(float(n)))
        fixed = temporal_noise(raw.transpose(0, 1).reshape(16, n, -1))
        torch.testing.assert_close(sample(raw, base).transpose(0, 1).reshape_as(fixed), fixed)
        shifted = sample(raw, ac) - sample(raw, base)
        torch.testing.assert_close(shifted.transpose(0, 1).reshape(16, n, -1).mean(1), torch.zeros(16, 2))
