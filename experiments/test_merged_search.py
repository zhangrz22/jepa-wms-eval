"""CPU regression tests for the shared Push-T and MetaWorld entry point."""
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from tensordict import TensorDict

from compare_plans import check_icem_budget, ev, progress_controls, reach_controls, search_budget, specs_for
from main_method import resolve_arms
import paired_eval_mw as mw
from omegaconf import OmegaConf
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

    def test_branch_replay_matches_real_exits_with_original_schedule(self):
        from branch_replay import digest, replay_trace

        def run(**controls):
            spec = dict(self.specs["spectral300"], dtype="fp32", **controls)
            p = planner_for(spec)
            p.unroll = lambda z, act_suffix: act_suffix
            p.set_objective(lambda pred, act, keepdims=False: .1 + (pred - .2).square().mean((0, 2)))
            return p, p.plan(torch.zeros(1)).actions

        trace = dict(steps=[])
        planner, forced = run(branch_trace=trace)
        meta = dict(planner.last_plan_meta, peak_vram_gb=0.)
        record = replay_trace(planner, trace, meta, 100., forced, lambda a: a.tolist())
        for t, cut in enumerate(record["cuts"]):
            for ratio in (0., .45, .001):
                p, out = run(adam_cut=t, restart_plateau_ratio=ratio)
                retry = ratio > 0 and cut["cost"] > ratio * record["first"]
                win = retry and record["retry_cost"] < cut["cost"]
                self.assertEqual(p.last_plan_meta["adam_steps_run"], t + 10 * retry)
                self.assertEqual(p.last_plan_meta["pre_restart_cost"], cut["cost"])
                self.assertEqual(digest(out.contiguous().numpy().tobytes()),
                                 record["retry_action"] if win else cut["action"])

    def test_calibrated_gate_reproduces_ratio_and_uses_only_primary_scores(self):
        import math
        from restart_gate import features

        def run(gate):
            p = planner_for(dict(self.specs["spectral300"], dtype="fp32", restart_gate=gate))
            p.unroll = lambda z, act_suffix: act_suffix
            p.set_objective(lambda pred, act, keepdims=False: .1 + (pred - .2).square().mean((0, 2)))
            action = p.plan(torch.zeros(1)).actions
            return p.last_plan_meta, action

        ratio = dict(intercept=0., weights=[1., 0., 0., 0., 0.], threshold=math.log(.45))
        main, a = run(None)
        fitted, b = run(ratio)
        self.assertEqual(main["did_restart"], fitted["did_restart"])
        self.assertTrue(torch.equal(a, b))
        for bias in (-1., 1.):
            result, _ = run(dict(intercept=bias, weights=[0.] * 5, threshold=0.))
            self.assertEqual(result["did_restart"], bias > 0)
            self.assertEqual(result["gate_inputs"], fitted["gate_inputs"])
        raw = [fitted[k] for k in ("pre_restart_cost", "iter0_min_cost", "cem_best_cost",
                                   "adam_initial_cost", "before_check", "center_cost", "neighborhood")]
        self.assertEqual(features(*raw), fitted["gate_inputs"])
        torch.testing.assert_close(torch.tensor(features(*(17*x for x in raw))),
                                   torch.tensor(fitted["gate_inputs"]))

    def test_midpoint_strictly_protects_the_mean_seed(self):
        # A global cost of .1 alone cannot trigger the exit at a .25 limit.
        for center, steps in ((.1, 5), (.25, 10), (.3, 10)):
            spec = dict(self.specs["spectral300"], dtype="fp32", midpoint_limit=.25)
            p = planner_for(spec)
            p.unroll = lambda z, act_suffix: act_suffix
            p._eval_costs = lambda z, actions, fp32_obj: torch.ones(actions.shape[1])
            def cost(pred, act, keepdims=False):
                values = torch.full((8,), center)
                values[1] = .1
                return values + 0 * pred.mean((0, 2))
            p.set_objective(cost)
            p.plan(torch.zeros(1))
            self.assertAlmostEqual(p.last_plan_meta["midpoint_ratio"], center)
            self.assertEqual(p.last_plan_meta["adam_steps_run"], steps)

    def test_main_resolves_to_published_spec_before_logging(self):
        cases = (("dino-wm", "val96_seed1_r8", "spectral300"),
                 ("dino-wm", "main96", "spectral300"),
                 ("jepa-wm", "val96_seed1_r8", "spectral150"),
                 ("dino-wm", "mw_reach_ep48", "guide_spectral"),
                 ("jepa-wm", "mw_reach_wall_ep48", "guide_spectral"))
        for model, split, name in cases:
            with self.subTest(model=model, split=split):
                arms = resolve_arms(["base", "main", "icem_ref"], model, split)
                self.assertEqual(arms, ["base", name, "icem_ref"])
                self.assertEqual(resolve_arms(arms, model, split), arms)
                specs = specs_for(SimpleNamespace(action_ratio=5), model)
                if split.startswith("mw_"):
                    specs.update(reach_controls(specs))
                config = Path(__file__).with_name("configs") / f"{name}.json"
                self.assertEqual(specs[arms[1]], ev.parse_spec(config.read_text()))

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

    def test_native_icem_paired_install_and_shift(self):
        for task, install, dims, rounds, count in (("pusht-base", ev.install_planner, 10, 30, 1742),
                                                   ("mw-reach", mw.install_planner, 20, 15, 1442)):
            cfg = OmegaConf.create(dict(action_ratio=5, task_specification=dict(task=task),
                planner=dict(planner_name="cem", iterations=rounds, horizon=6, num_samples=300,
                             num_elites=10, num_act_stepped=6 if dims == 10 else 3)))
            model = SimpleNamespace(action_dim=dims, unroll=lambda z, a: a, model=SimpleNamespace(predictor=None))
            agent = ev.GC_Agent.__new__(ev.GC_Agent)
            agent.cfg, agent.model, agent.device = cfg, model, torch.device("cpu")
            agent.local_gpu_generator = torch.Generator()
            agent.preprocessor = SimpleNamespace(normalize_actions=lambda x: x.expand(-1, 4))
            spec = self.specs["icem_ref"]
            actions = []
            for chunk in (None, 100):
                planner = install(cfg, agent, model, dict(spec, eval_chunk_size=chunk), None)
                self.assertEqual(cfg.planner.planner_name, "cem")
                planner.device = agent.device
                planner.set_objective(lambda pred, act: (pred - .25).square().mean((0, 2)))
                planner.reset_episode_state()
                agent.local_gpu_generator.manual_seed(7)
                actions.append(planner.plan(None).actions)
                check_icem_budget(cfg, spec, planner.last_plan_meta, 6)
                self.assertEqual(planner.last_plan_meta["total_candidates"], count)
                if dims == 20:
                    self.assertLessEqual(float(actions[-1].abs().max()), 1)
                    for h in (6, 5, 2):
                        planner.plan(None, steps_left=h)
                        check_icem_budget(cfg, spec, planner.last_plan_meta, h, shifted=True)
                        self.assertEqual(planner.last_plan_meta["total_candidates"], count + 3)
            torch.testing.assert_close(*actions)

    def test_cached_elites_update_the_mean_but_do_not_trigger_handoff(self):
        spec = dict(self.specs["spectral300_reuse"], dtype="fp32", adam_steps=0, adam_k=0,
                    restart_plateau_ratio=0., cem_iters_max=5)
        planner = planner_for(spec)
        pools = []
        def score(z, actions, fp32_obj):
            scores = torch.arange(300, dtype=torch.float32) + 10
            i = len(pools) % 4
            if i == 1:
                scores[:2] = torch.tensor([.1, .2])
            if i == 2:
                scores[0] = .5
            if i == 3:
                scores[:3] = torch.tensor([.6, .7, .8])
            pools.append(actions.clone())
            return scores
        planner._eval_costs = score
        for _ in range(2):
            planner.plan(torch.zeros(1))
            info = planner.last_plan_meta
            self.assertEqual(info["cem_iters"], 4)
            self.assertTrue(info["elite_handoff"])
            self.assertEqual(info["cached_candidates"], 9)
            self.assertEqual(info["total_candidates"], 1200)
            # Round 3 has only one fresh success. Its next mean includes the old top two
            # and the best remaining score (10) retained from round 1.
            expected = torch.cat((pools[-3][:, :2], pools[-2][:, :1], pools[-4][:, :1],
                                  pools[-2][:, 1:7]), dim=1)
            torch.testing.assert_close(pools[-1][:, 0], expected.mean(1))

    def test_relaxed_support_still_requires_a_fresh_plan_at_target(self):
        for best, center, expected in ((4., 6., 2), (5., 6., 3), (4., 7., 3)):
            spec = dict(self.specs["adaptive_handoff"], dtype="fp32", adam_steps=0, adam_k=0,
                        restart_plateau_ratio=0., cem_iters_max=3)
            planner = planner_for(spec)
            def score(z, actions, fp32_obj):
                costs = torch.full((300,), 10.)
                if score.calls:
                    costs[:3] = torch.tensor([center, best, 6.])
                score.calls += 1
                return costs
            score.calls = 0
            planner._eval_costs = score
            planner.plan(torch.zeros(1))
            self.assertEqual(planner.last_plan_meta["cem_iters"], expected)
            self.assertEqual(planner.last_plan_meta["elite_handoff"], expected == 2)

    def test_adaptive_adam_counts_terminal_score_and_protects_unsolved_plans(self):
        for cost, steps in ((.4, 5), (.7, 10)):
            spec = dict(self.specs["adaptive_refine"], dtype="fp32", restart_plateau_ratio=0.)
            planner = planner_for(spec)
            planner._eval_costs = lambda z, actions, fp32_obj: torch.ones(actions.shape[1])
            planner.unroll = lambda z, act_suffix: act_suffix
            planner.set_objective(lambda pred, act, keepdims=False: cost + 0 * pred.mean((0, 2)))
            planner.plan(torch.zeros(1))
            meta = planner.last_plan_meta
            self.assertEqual(meta["adam_steps_run"], steps)
            self.assertAlmostEqual(meta["pre_restart_cost"], cost)
            self.assertEqual(meta["total_candidates"], search_budget(spec, meta) + 8 * (steps + 2))
            self.assertEqual(meta["total_pred_steps"], 6 * meta["total_candidates"])

    def test_remaining_budget_protects_both_returnable_plans(self):
        # A global record on step 1 permits exit at 6/10. A mean-only gain
        # on step 5 delays it to 8. No gain over the initial seeds uses all steps.
        for horizon, gain, mean_step, expected in ((10, True, 0, 6), (10, True, 5, 8),
                                                   (10, False, 5, 10), (7, True, 0, 4)):
            spec = dict(progress_controls(self.specs["spectral300"])["remaining_refine"],
                        dtype="fp32", adam_steps=horizon, restart_plateau_ratio=0.)
            planner = planner_for(spec)
            planner._eval_costs = lambda z, actions, fp32_obj: torch.ones(actions.shape[1])
            planner.unroll = lambda z, act_suffix: act_suffix
            def cost(pred, act, keepdims=False):
                values = torch.ones(8)
                values[1] = .3 if gain and cost.step else .5
                if mean_step == cost.step:
                    values[0] = .7
                cost.step += 1
                return values + 0 * pred.mean((0, 2))
            cost.step = 0
            planner.set_objective(cost)
            planner.plan(torch.zeros(1))
            meta = planner.last_plan_meta
            self.assertEqual(meta["adam_steps_run"], expected)
            self.assertEqual(meta["adam_last_gain"], max(mean_step, int(gain)))
            self.assertEqual(meta["total_candidates"], search_budget(spec, meta) + 8 * (expected + 2))

    def test_progress_uses_ranks_and_a_scale_free_restart(self):
        for scale in (1e-8, 1., 1024.):
            for value, restart in ((.21, False), (.30, True)):
                spec = dict(progress_controls(self.specs["spectral300"])["progress"], dtype="fp32")
                planner = planner_for(spec)
                planner.unroll = lambda z, act_suffix: act_suffix
                planner.set_objective(lambda pred, act, keepdims=False: scale * value + 0 * pred.mean((0, 2)))
                def score(z, actions, fp32_obj, for_restart_cem=False):
                    costs = torch.ones(300)
                    if not for_restart_cem:
                        # The third round resets the streak. One or two new records cannot.
                        k, v = [(1, .50), (1, .40), (3, .35), (2, .34), (1, .36)][score.i]
                        costs[:k] = v
                        score.i += 1
                    return costs * scale
                score.i = 0
                planner._eval_costs = score
                planner.plan(torch.zeros(1))
                meta = planner.last_plan_meta
                self.assertEqual(score.i, 5)
                self.assertAlmostEqual(meta["restart_target"], .5)
                self.assertEqual(meta["did_restart"], restart)
                self.assertEqual(meta["adam_steps_run"], 3 + 10 * restart)
                self.assertEqual(meta["total_candidates"], 1500 + 40 + 1596 * restart)

    def test_record_controls_keep_published_width_and_actuation(self):
        for name in ("spectral150", "spectral300", "guide_spectral"):
            main = dict(self.specs, **reach_controls(self.specs))[name]
            plans = progress_controls(main)
            self.assertEqual(plans["record_refine"], dict(main, adam_record_patience=3))
            full = plans["progress"]
            self.assertEqual(full["median_restart"], name != "guide_spectral")
            for key in ("cem_samples", "cem_spectral_frames", "damp_reach", "goal_feedback"):
                self.assertEqual(main.get(key), full.get(key))

    def test_scaled_elite_count_and_cold_restart(self):
        spec = dict(self.specs["taper5_reuse"], dtype="fp32", restart_plateau_ratio=.01)
        planner = planner_for(spec)
        planner.unroll = lambda z, act_suffix: act_suffix
        planner.set_objective(lambda pred, act, keepdims=False: 1 + (pred - .2).square().mean((0, 2)))
        planner.plan(torch.zeros(1))
        meta = planner.last_plan_meta
        self.assertTrue(meta["did_restart"])
        reduced = meta["cem_iters"] - 2 - 5
        self.assertGreater(reduced, 0)
        self.assertEqual(meta["cached_candidates"], 3 + reduced)
        self.assertEqual(meta["total_candidates"], 300 * 7 + 150 * reduced + 2 * 96)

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
