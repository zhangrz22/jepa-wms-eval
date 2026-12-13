"""CPU regression tests for the shared Push-T and MetaWorld entry point."""
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from tensordict import TensorDict

from compare_plans import ev, reach_controls, search_budget, specs_for
from paired_eval_mw import damp_reach_actions, parse_spec as parse_mw_spec
from experiments.hybrid_planner import HybridCEMAdamPlanner
from research.cem_interventions.policies import temporal_noise


def planner_for(spec):
    return HybridCEMAdamPlanner(
        unroll=None, exp_cfg=spec, horizon=6, action_dim=10, num_samples=300, num_elites=10,
        num_act_stepped=6, local_generator=torch.Generator().manual_seed(7),
    )


class SharedSearchTest(unittest.TestCase):
    def setUp(self):
        self.specs = specs_for(SimpleNamespace(action_ratio=5), "dino-wm")

    def test_published_configs_match_the_evaluated_arms(self):
        for model in ("dino-wm", "jepa-wm"):
            specs = specs_for(SimpleNamespace(action_ratio=5), model)
            for name in ("spectral150", "spectral300"):
                with self.subTest(model=model, arm=name):
                    config = Path(__file__).with_name("configs") / f"{name}.json"
                    self.assertEqual(ev.parse_spec(config.read_text()), specs[name])

    def test_reach_damping_uses_only_hand_xyz_and_keeps_raw_gripper(self):
        mean = torch.tensor([.1, -.2, .3, -.4])
        std = torch.tensor([.5, .25, 1., 2.])
        prep = SimpleNamespace(denormalize_actions=lambda x: x * std + mean,
                               normalize_actions=lambda x: (x - mean) / std)
        raw = torch.tensor([[2., -.5, .25, .6]]).expand(15, -1)
        planned = prep.normalize_actions(raw).reshape(3, 20)
        obs = torch.tensor([[.25, 0., 0., 1.]])
        goal = torch.zeros_like(obs)
        cold, start, gain = damp_reach_actions(planned, obs, goal, None, prep)
        self.assertIs(cold, planned)
        self.assertEqual((start, gain), (.25, 1.))
        for d, g in ((.25, .5), (0., 0.), (.75, 1.)):
            obs[0, 0] = d
            result, distance, gain = damp_reach_actions(planned, obs, goal, 1., prep)
            self.assertEqual((distance, gain), (d, g))
            self.assertEqual(result.shape, planned.shape)
            x = prep.denormalize_actions(result.reshape(-1, 4))
            torch.testing.assert_close(x[:, :3], raw[:, :3].clamp(-1, 1)*g if g < 1 else raw[:, :3])
            self.assertTrue(torch.equal(result[:, 3::4], planned[:, 3::4]))

    def test_published_reach_policy_matches_both_models(self):
        config = Path(__file__).with_name("configs") / "guide_spectral.json"
        for model in ("dino-wm", "jepa-wm"):
            specs = specs_for(SimpleNamespace(action_ratio=5), model)
            self.assertEqual(parse_mw_spec(config.read_text()), reach_controls(specs)["guide_spectral"])

    def test_goal_feedback_only_changes_nearby_translation(self):
        prep = SimpleNamespace(denormalize_actions=lambda x: x.clone(), normalize_actions=lambda x: x)
        action = torch.tensor([[.4, -.4, .2, .8]]).repeat(2, 5)
        goal = torch.tensor([[.25, 0., 0., 1.]])
        obs = torch.zeros_like(goal)
        result, d, g = damp_reach_actions(action, obs, goal, 1., prep, goal_feedback=True)
        self.assertEqual((d, g), (.25, .5))
        torch.testing.assert_close(result, torch.tensor([[.45, -.2, .1, .8]]).repeat(2, 5))
        far, _, _ = damp_reach_actions(action, obs, goal, .4, prep, goal_feedback=True)
        self.assertIs(far, action)
        stop, _, _ = damp_reach_actions(action, goal, goal, 0., prep, goal_feedback=True)
        self.assertTrue(torch.equal(stop.reshape(-1, 4)[:, :3], torch.zeros(10, 3)))
        self.assertTrue(torch.equal(stop[:, 3::4], action[:, 3::4]))

    def test_main_spectrum_and_hybrid_layout(self):
        for n in (150, 300):
            raw = torch.randn(6, n, 10, generator=torch.Generator().manual_seed(7))
            physical = raw.transpose(0, 1).reshape(n, 30, 2)
            # The original main formula, independently of the shared helper.
            weights = torch.fft.rfftfreq(30).clamp_min(1/30).pow(-1.)
            energy = weights[0]**2 + weights[-1]**2 + 2 * (weights[1:-1]**2).sum()
            reference = torch.fft.irfft(torch.fft.rfft(physical, dim=1) * weights[None, :, None],
                                       n=30, dim=1) * (30/energy).sqrt()
            self.assertTrue(torch.equal(temporal_noise(physical), reference))
            planner = planner_for(self.specs[f"spectral{n}"])
            actual = planner._cem_noise(6, n, "cpu")
            self.assertTrue(torch.equal(actual, reference.reshape(n, 6, 10).transpose(0, 1)))
            control = planner_for(self.specs["quick150" if n == 150 else "quick3"])
            self.assertTrue(torch.equal(control._cem_noise(6, n, "cpu"), raw))
            self.assertTrue(torch.equal(control.local_generator.get_state(), planner.local_generator.get_state()))
        with self.assertRaises(ValueError):
            planner_for(dict(self.specs["spectral150"], cem_correlated_block=5))._cem_noise(6, 150, "cpu")

    def test_reuse_scores_and_actions(self):
        def unroll(z, actions=None, act_suffix=None):
            x = actions if actions is not None else act_suffix
            return TensorDict({"visual": x.cumsum(0)}, batch_size=[])

        def plan(method):
            planner = ev.CEMPlanner(unroll, num_samples=300, num_elites=10, horizon=6, action_dim=10,
                                    num_act_stepped=6, local_generator=torch.Generator().manual_seed(7))
            planner.device = torch.device("cpu")
            planner.set_objective(lambda pred, act: pred["visual"][-1].square().mean(-1))
            agent = SimpleNamespace(planner=planner, act=lambda obs, steps_left: planner.plan(obs, steps_left).actions)
            if method == "spectrum":
                act, counts, audit = ev.configure_search(agent, method, 0, 30)
            else:
                act, counts, audit = ev.configure_icem(agent, method, 0, 16, 0)
            return act(torch.zeros(1), steps_left=6), counts(), audit()

        full, budget, trace = plan("fixed16")
        reuse, costs, logged = plan("reuse12")
        self.assertEqual(budget, (16, 3069 * 6))
        self.assertEqual(costs, (16, (3069 + 194) * 6))
        self.assertEqual(logged["widths"], [14] + [12] * 15)
        # With CUDA autocast disabled on CPU the two score functions are identical.
        self.assertEqual(trace["orders"], logged["orders"])
        self.assertTrue(torch.equal(full, reuse))
        adaptive, counts, _ = plan("spectrum")
        self.assertTrue(torch.isfinite(adaptive).all())
        self.assertEqual(counts, (30, 4200 * 6))

    def test_spectral_restart_accounting(self):
        for width in (150, 300):
            for restart in (False, True):
                spec = dict(self.specs[f"spectral{width}"], dtype="fp32",
                            restart_plateau_ratio=0.01 if restart else 0)
                planner = planner_for(spec)
                planner.unroll = lambda z, act_suffix: act_suffix
                planner.set_objective(lambda pred, act, keepdims=False: 1 + (pred - .2).square().mean((0, 2)))
                result = planner.plan(torch.zeros(1))
                info = planner.last_plan_meta
                self.assertEqual(info["did_restart"], restart)
                self.assertEqual(info["spectral_steps"], 30)
                self.assertEqual(info["total_candidates"], width * info["cem_iters"] + 96 * (1 + restart))
                self.assertEqual(info["total_pred_steps"], 6 * info["total_candidates"])
                self.assertEqual(result.actions.shape, (6, 10))
                self.assertTrue(torch.isfinite(result.actions).all())

    def test_transfer_specs_and_tail_lengths(self):
        jepa = specs_for(SimpleNamespace(action_ratio=5), "jepa-wm")
        for name in ("spectral150", "spectral300", "spectral96", "no_restart"):
            self.assertEqual(self.specs[name], jepa[name])
        self.assertNotIn("spectrum", jepa)
        for horizon in (6, 5, 2):
            spec = dict(jepa["no_restart"], dtype="fp32")
            planner = planner_for(spec)
            planner.action_dim = 20
            planner.num_act_stepped = 3
            planner.unroll = lambda z, act_suffix: act_suffix
            planner.set_objective(lambda pred, act, keepdims=False: 1 + (pred - .2).square().mean((0, 2)))
            result = planner.plan(torch.zeros(1), steps_left=horizon)
            info = planner.last_plan_meta
            self.assertEqual(result.actions.shape, (min(3, horizon), 20))
            self.assertEqual(info["spectral_steps"], horizon * 5)
            self.assertFalse(info["did_restart"])
            self.assertEqual(info["total_candidates"], info["cem_iters"] * 150 + 96)

    def test_taper_keeps_first_two_rounds_and_restarts_wide(self):
        sizes = []
        spec = dict(self.specs["taper"], dtype="fp32", restart_plateau_ratio=0.01)
        planner = planner_for(spec)
        def score(z, act_suffix):
            sizes.append(act_suffix.shape[1])
            return act_suffix
        planner.unroll = score
        planner.set_objective(lambda pred, act, keepdims=False: 1 + (pred - .2).square().mean((0, 2)))
        planner.plan(torch.zeros(1))
        meta = planner.last_plan_meta
        self.assertTrue(meta["did_restart"])
        expected = [300, 300] + [150] * (meta["cem_iters"] - 7) + [300] * 5
        self.assertEqual([n for n in sizes if n > 8], expected)
        self.assertEqual(search_budget(spec, meta), sum(expected))
        self.assertEqual(meta["total_candidates"], sum(expected) + 2 * 96)

    def test_loss_scale_preserves_fp32_update(self):
        actions, gradients = [], []
        for scale in (1, 1024):
            spec = dict(self.specs[f"grad{scale}"], dtype="fp32", restart_plateau_ratio=0.01)
            planner = planner_for(spec)
            planner.unroll = lambda z, act_suffix: act_suffix
            planner.set_objective(lambda pred, act, keepdims=False: 1 + (pred - .2).square().mean((0, 2)))
            actions.append(planner.plan(torch.zeros(1)).actions)
            self.assertTrue(planner.last_plan_meta["did_restart"])
            gradients.append(planner.last_plan_meta["first_grad_norm"])
        self.assertEqual(gradients[0], gradients[1])
        self.assertTrue(torch.equal(*actions))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
