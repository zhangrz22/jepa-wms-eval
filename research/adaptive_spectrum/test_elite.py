import torch
from research.adaptive_spectrum.elite import update
from research.adaptive_spectrum.spectrum import prior


def test_elite():
    gen = torch.Generator().manual_seed(17)
    for h in (1, 6):
        n = h * 5
        raw = torch.randn(h, 12, 10, generator=gen)
        raw[:, 1:4] = 3
        score = torch.arange(12.)
        p = prior(n, "cpu")
        out = update(raw, score, p, 3)
        assert out[0] > p[0]
        total = 2*out.sum() - out[0] - (0 if n%2 else out[-1])
        torch.testing.assert_close(total, torch.tensor(float(n)))
        raw[:, 0] = 1e5
        score[0] = 888
        torch.testing.assert_close(update(raw, score, p, 3), out)
        shuffled = update(raw, score, p, 3, torch.arange(10, -1, -1))
        assert shuffled[0] < out[0]
        torch.testing.assert_close(update(raw.zero_(), score, p, 3), p)
