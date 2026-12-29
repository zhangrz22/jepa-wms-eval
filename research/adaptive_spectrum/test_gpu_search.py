"""Run on CPU to compare with native optimized CEM before assigning a GPU."""
import torch
from research.adaptive_spectrum.gpu import search
from research.optcem.agent import spectral_noise
from evals.simu_env_planning.planning.planning.planner import CEMPlanner


def test_search():
    gen = torch.Generator().manual_seed(123)
    target = torch.linspace(-1., 1., 60).reshape(6, 1, 10)
    reference = []

    def objective(pred, actions):
        reference.append(actions.clone())
        return (actions-target).square().sum((0, 2))

    planner = CEMPlanner(lambda z, a: a, iterations=5, num_samples=300, horizon=6,
                         action_dim=10, num_elites=10, local_generator=gen)
    planner.set_objective(objective)
    planner.omit_diagnostics = True
    planner.device = "cpu"
    planner.noise_transform = spectral_noise
    expected = planner.plan(None).actions
    final_state = gen.get_state()
    traces = []
    for adaptive in [False, True]:
        calls = []

        def score(a):
            calls.append(a)
            return (a-target).square().sum((0, 2))

        mean, best, trace = search(score, gen.manual_seed(123), "cpu", adaptive)
        assert torch.equal(final_state, gen.get_state()) and len(calls) == 5
        torch.testing.assert_close(calls[0], reference[0], atol=1e-5, rtol=1e-5)
        if not adaptive:
            torch.testing.assert_close(mean, expected, atol=1e-5, rtol=1e-5)
        traces.append(trace)
    torch.testing.assert_close(traces[0][0], traces[1][0])
    assert not torch.equal(traces[0][1:], traces[1][1:])


if __name__ == "__main__":
    test_search()
