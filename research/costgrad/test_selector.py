import unittest
from types import SimpleNamespace

import torch
from tensordict import TensorDict

from evals.simu_env_planning.planning.costgrad import compressed, probe, select, subset


class SelectorTests(unittest.TestCase):
    def test_one_step_visual_only(self):
        def zero(x):
            self.assertFalse(x.any())
            return x

        def forward(x, a, p):
            self.assertEqual(x.shape[1], 1)
            return x, None, None

        wm = SimpleNamespace(encode_act=zero, encode_proprio=zero, forward_pred=forward, proprio_dim=2)
        model = SimpleNamespace(model=wm, action_dim=5)
        x = torch.zeros(1, 2, 1, 16, 16, 1)
        x[:, 0, :, 1, 1] = 99
        x[:, 1, :, 2, 1] = 2
        goal = torch.zeros_like(x[:, -1:])
        goal[..., 3, 1, :] = 3
        p = torch.arange(256).view(1, 1, 256, 1)
        z = TensorDict({"visual": x, "proprio": p})
        with torch.no_grad():
            ids = probe(model, z, goal, 2)
        self.assertEqual(ids.tolist(), [33, 49])
        self.assertEqual(subset(z, ids)["proprio"].flatten().tolist(), [33, 49])
        self.assertEqual(subset(goal, ids).flatten().tolist(), [0, 3])

    def test_anchor_mix(self):
        scores = torch.arange(256, dtype=torch.float)
        rng = torch.Generator().manual_seed(1)
        state = rng.get_state()
        pure = select(scores, 128, 0., rng)
        self.assertTrue(torch.equal(pure, torch.arange(128, 256)))
        self.assertTrue(torch.equal(state, rng.get_state()))
        ids = select(scores, 128, .8, rng)
        self.assertEqual(ids.unique().numel(), 128)
        self.assertTrue(torch.equal(ids[-26:], torch.arange(230, 256)))
        self.assertTrue(torch.equal(ids, select(scores, 128, .8, torch.Generator().manual_seed(1))))
        self.assertTrue(torch.equal(select(scores, 256, .8, rng), torch.arange(256)))

    @torch.no_grad()
    def test_dino_predictor_matches_dense_masked_reference(self):
        from app.plan_common.models.vit import ViTPredictor

        ids = torch.tensor([2, 17, 119, 239])
        positions = torch.cat([ids, ids + 256])
        frames = torch.arange(2).repeat_interleave(256)
        active = torch.isin(torch.arange(512), positions)
        mask = (frames[:, None] >= frames[None, :]) & active[None, :]
        inputs = torch.randn(1, 512, 8)
        for sdpa in (True, False):
            pred = ViTPredictor(num_frames=2, num_patches=256, dim=8, depth=1,
                                heads=1, dim_head=8, mlp_dim=8, use_sdpa=sdpa).eval()
            wm = SimpleNamespace(predictor=pred, pred_type="dino_wm")
            full = pred(inputs)
            with compressed(wm, torch.arange(256), 2):
                torch.testing.assert_close(pred(inputs), full)
            with compressed(wm, ids, 2):
                sparse = pred(inputs[:, positions])
            attn = pred.transformer.layers[0][0]
            attn.active_mask = mask
            dense = pred(inputs)
            del attn.active_mask
            torch.testing.assert_close(sparse, dense[:, positions])
            torch.testing.assert_close(pred(inputs), full)

    def test_sparse_positions_and_cleanup(self):
        for arch in ["AdaLN", "dino_wm"]:
            attn = SimpleNamespace()
            pred = SimpleNamespace(cond_tokens=0, pos_embedding=torch.arange(512).reshape(1, 512, 1),
                                   transformer=SimpleNamespace(layers=[(attn, None)]))
            wm = SimpleNamespace(predictor=pred, pred_type=arch)
            with self.assertRaisesRegex(RuntimeError, "abort"):
                with compressed(wm, torch.tensor([9, 127]), 2):
                    pos = pred.active_positions if arch == "AdaLN" else pred.active_embedding
                    self.assertEqual(pos.flatten().tolist(), [9, 127, 265, 383])
                    mask = pred.active_mask if arch == "AdaLN" else attn.active_mask
                    self.assertFalse(mask[:2, 2:].any())
                    self.assertTrue(mask[2:].all())
                    raise RuntimeError("abort")
            self.assertFalse(any(k.startswith("active_") for obj in (pred, attn) for k in vars(obj)))


if __name__ == "__main__":
    unittest.main()
