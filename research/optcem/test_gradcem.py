"""Compare microbatching against a single population, optionally against author code."""
from types import SimpleNamespace
import torch
from research.optcem.gradcem import plan


def check(reference=None):
    target = torch.linspace(-1., 1., 60).reshape(6, 1, 10)
    def loss(a):
        return (a-target).square().mean((0, 2))

    results = []
    for chunk in (10, 100):
        p = SimpleNamespace(horizon=6, num_samples=100, num_elites=20, iterations=10,
                            action_dim=10, num_act_stepped=6, device="cpu",
                            local_generator=torch.Generator().manual_seed(17),
                            objective=lambda pred, a, keepdims: loss(pred),
                            unroll=lambda z, a: a)
        out = plan(p, None, chunk=chunk)
        assert p.grad_trace.shape == (10, 2) and p.grad_trace[-1, 0] < p.grad_trace[0, 0]
        results.append(out.actions)
    torch.testing.assert_close(*results)
    if reference:
        env = SimpleNamespace(a_size=10, reset_state=lambda n: None, rollout=lambda a: -loss(a))
        torch.manual_seed(17)
        ref = reference(6, 10, 100, 20, env, "cpu").forward(1, return_plan=True)
        torch.testing.assert_close(results[0], ref[:, 0])
        print("Max difference", (results[0]-ref[:, 0]).abs().max().item())


def test_microbatch_equivalence():
    check()


if __name__ == "__main__":
    check()
