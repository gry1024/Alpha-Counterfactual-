"""Fit/evaluation parity and preservation of ranking metrics on synthetic data."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch

from .alpha_pool import AlphaCFPool
from .normalization import SIGNAL_NORMALIZATION, combine, zscore


class Feature:
    def __init__(self, index, power=1, scale=1, shift=0):
        self.index, self.power, self.scale, self.shift = index, power, scale, shift

    def evaluate(self, data):
        return self.scale * data.data[:, self.index, :] ** self.power + self.shift

    def __str__(self):
        return str((self.index, self.power, self.scale, self.shift))


class NormalizationTests(unittest.TestCase):
    def make_pool(self):
        generator = torch.Generator().manual_seed(73)
        a = torch.randn(30, 8, generator=generator).exp()
        b = torch.randn(30, 8, generator=generator)
        a[0, 0], b[1, 2] = torch.nan, torch.inf
        a[2], b[3] = 1., torch.nan
        data = SimpleNamespace(data=torch.stack((a, b), dim=1), max_backtrack_days=0)
        target = 0.03 * zscore(a) - 0.02 * zscore(b)
        pool = AlphaCFPool(data, target, SimpleNamespace(chunk_size=7, pool_capacity=2))
        pool.initialize([Feature(0), Feature(1)])
        return pool

    def test_frozen_weights_reproduce_training_combination_in_evaluation(self):
        pool = self.make_pool()
        saved = json.loads(json.dumps(pool.to_dict(), allow_nan=False))
        self.assertEqual(saved["signal_normalization"], SIGNAL_NORMALIZATION)
        fitted = torch.stack([pool.signal(e) for e in pool.exprs], dim=-1) @ torch.tensor(saved["weights"], dtype=torch.float64)
        evaluated = combine(pool.exprs, pool.data, saved["weights"])
        torch.testing.assert_close(fitted, evaluated, rtol=0, atol=0)
        torch.testing.assert_close(evaluated, pool.target, rtol=1e-8, atol=1e-10)
        self.assertAlmostEqual(pool.utility(), pool.score_signals(evaluated.unsqueeze(0)).item())
        self.assertTrue(all(set(m) == {"reward", "ic", "cost"} for m in saved["metrics"]))
        rank_combination = torch.stack([pool.evaluate(e)["signal"].nan_to_num().double()
                                       for e in pool.exprs], dim=-1) @ torch.tensor(saved["weights"], dtype=torch.float64)
        self.assertFalse(torch.allclose(rank_combination, evaluated))

    def test_missing_constant_singleton_and_extreme_values_are_finite(self):
        values = torch.tensor([[1., 2., 3., float('nan')], [4., 4., 4., 4.],
                               [float('inf'), 1., float('nan'), -float('inf')],
                               [float('nan')] * 4, [1e30, 2e30, 3e30, 4e30],
                               [1e-30, 2e-30, 3e-30, 4e-30]])
        result = zscore(values)
        self.assertTrue(result.isfinite().all())
        torch.testing.assert_close(result[1:4], torch.zeros_like(result[1:4]))
        torch.testing.assert_close(result[0, :3], torch.tensor([-1.224744871391589, 0., 1.224744871391589], dtype=torch.float64))
        self.assertEqual(result[0, 3], 0.)
        torch.testing.assert_close(result[4:].mean(1), torch.zeros(2, dtype=torch.float64), atol=1e-12, rtol=0)
        torch.testing.assert_close(result[4:].square().mean(1), torch.ones(2, dtype=torch.float64))

    def test_rank_metrics_stay_rank_based_but_nonlinear_factors_are_not_equivalent(self):
        pool = self.make_pool()
        left, nonlinear, affine = Feature(0), Feature(0, power=3), Feature(0, scale=-5, shift=7)
        self.assertTrue(pool.rank_equivalent(left, nonlinear))
        self.assertEqual(pool.edit_outcome(left, nonlinear)["delta_win_rate"], 0.)
        self.assertEqual(pool.evaluate(left)["reward"], pool.evaluate(nonlinear)["reward"])
        self.assertEqual(pool.evaluate(left)["cost"], pool.evaluate(nonlinear)["cost"])
        self.assertFalse(pool.equivalent(left, nonlinear))
        self.assertTrue(pool.equivalent(left, affine))

    def test_zscore_is_cross_sectional_not_fit_on_other_dates(self):
        pool = self.make_pool()
        raw = pool.data.data[:, 0, :].clone()
        original = zscore(raw)
        raw[10:] *= 1234
        torch.testing.assert_close(zscore(raw)[:10], original[:10], rtol=0, atol=0)

    def test_evaluation_subprocess_respects_inherited_gpu_isolation(self):
        import run_adaptive_combination as evaluation
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "pool.json"
            source.write_text("{}")
            args = SimpleNamespace(window="inf", cuda=0, preserve_cuda_visible_devices=True,
                instruments="csi300", label_days=20, train_end_year=2021, expressions_file=str(source))
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2"}), \
                    patch.object(evaluation.torch.cuda, "is_available", return_value=True), \
                    patch.object(evaluation, "StockData", side_effect=RuntimeError("stop before data load")) as data:
                with self.assertRaisesRegex(RuntimeError, "stop before data load"):
                    evaluation.run(args)
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "2")
                self.assertEqual(data.call_args.kwargs["device"], torch.device("cuda:0"))
                args.preserve_cuda_visible_devices, args.cuda = False, 3
                with self.assertRaisesRegex(RuntimeError, "stop before data load"):
                    evaluation.run(args)
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "3")
                self.assertEqual(data.call_args.kwargs["device"], torch.device("cuda:0"))


if __name__ == "__main__":
    unittest.main()
