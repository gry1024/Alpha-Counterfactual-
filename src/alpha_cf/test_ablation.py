"""Checks for paired edits, committed rankings and model-visible feedback."""
import random
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from .ablation import configure, feedback_view
from .alpha_pool import AlphaCFPool
from .expression import ablate, parse
from .trainer import AlphaCFTrainer, LLMUnavailable, faithfulness


class AttributionTests(unittest.TestCase):
    def test_edits_share_the_same_calendar(self):
        pool = AlphaCFPool.__new__(AlphaCFPool)
        wins = {"parent": [True, True, False, False], "inert": [True, True, False, False],
                "changed": [False, True, True, False], "all": [True] * 4}
        pool.evaluate = lambda name: {"wins": torch.tensor(wins[name])}
        self.assertEqual(pool.edit_outcome("parent", "inert"), dict(pn=0., ps=0., delta_win_rate=0.))
        self.assertEqual(pool.edit_outcome("parent", "changed"), dict(pn=.5, ps=.5, delta_win_rate=0.))
        self.assertIsNone(pool.edit_outcome("all", "parent")["ps"])

    def test_faithfulness_uses_both_rankings(self):
        rows = [dict(pn_rank=i, ps_rank=i, pn=i / 4, ps=1 - i / 4) for i in (1, 2, 3)]
        self.assertAlmostEqual(faithfulness(rows), 0.)
        rows[0]["ps"] = None
        self.assertIsNone(faithfulness(rows))
        self.assertIsNone(faithfulness(rows[1:2]))

    def test_only_one_component_changes(self):
        args = SimpleNamespace(max_depth=10, max_nodes=60, max_backtrack=100)
        expr = parse("TsMean(Abs($close),5)", args)
        for path, replacement in (([], "Abs($close)"), ([], "TsMean(Abs($close),10)"),
                                  ([], "TsMax(Abs($close),5)"), ([0, 0], "$open")):
            ablate(expr, dict(path=path, replacement=replacement), args)
        for replacement in ("$open", "TsMax(Abs($close),10)", "TsMean(Abs($open),5)"):
            with self.assertRaises(ValueError):
                ablate(expr, dict(path=[], replacement=replacement), args)


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(id="m1", factor="A", pn=.1, ps=.2, delta_win_rate=.05, pn_rank=1, ps_rank=1),
                     dict(id="m1", factor="B", pn=.4, ps=.5, delta_win_rate=.08, pn_rank=1, ps_rank=1)]
        self.parents = [(r["factor"], dict(expression=r["factor"], mechanisms=[r])) for r in self.rows]

    def test_scalar_and_shuffle_only_expose_their_own_feedback(self):
        state = random.getstate()
        scalar = feedback_view(self.parents, "scalar", 1, 1, Mock())[0][1]["mechanisms"][0]
        self.assertNotIn("pn", scalar)
        self.assertNotIn("ps", scalar)
        self.assertEqual(scalar["delta_win_rate"], .05)
        shuffled = feedback_view(self.parents, "shuffled", 1, 1, Mock())[0][1]["mechanisms"][0]
        self.assertEqual((shuffled["pn"], shuffled["ps"]), (.4, .5))
        self.assertNotIn("delta_win_rate", shuffled)
        self.assertEqual(self.rows[0]["pn"], .1)
        self.assertEqual(random.getstate(), state)
        single = feedback_view(self.parents[:1], "shuffled", 1, 1, Mock())[0][1]["mechanisms"][0]
        self.assertIsNone(single["pn"])

    def test_ablations_disable_one_component(self):
        for name, flag in (("no-commit", "no_prediction"), ("no-memory", "no_memory"),
                           ("no-pool-selection", "no_pool_selection")):
            args = SimpleNamespace(ablation=name, seed=9, feedback_seed=None, no_prediction=False,
                no_cf_evidence=False, no_pool_selection=False, no_memory=False)
            configure(args)
            self.assertTrue(getattr(args, flag))
            self.assertEqual(args.feedback_mode, "real")
            self.assertEqual(args.feedback_seed, args.seed)

    def test_no_memory_hides_ancestors_during_both_model_calls(self):
        trainer = AlphaCFTrainer.__new__(AlphaCFTrainer)
        trainer.args = SimpleNamespace(no_memory=True, no_prediction=False, llm_only=False,
                                       max_nodes=60, max_depth=10, max_backtrack=100)
        expr = parse("$close", trainer.args)
        trainer.factor_ids = {"$close": "f0"}
        trainer.chain_ids = {"$close": "f0"}
        trainer.memory = {"f0": [dict(secret="past observations")]}
        trainer.pool = Mock(exprs=[expr])
        trainer.pool.evaluate.return_value = dict(reward=.1, wins=torch.tensor([True, False]))
        self.assertEqual(trainer.reasoning_context(expr)["history"], [])
        trainer.ask = Mock(return_value={"offspring": []})
        trainer.evolve(dict(expression="$close", mechanisms=[]), [])
        self.assertEqual(trainer.ask.call_args.args[1]["historical_memory"], [])

    def test_exhausted_evolution_retains_parent_and_finishes_round(self):
        trainer = AlphaCFTrainer.__new__(AlphaCFTrainer)
        trainer.args = SimpleNamespace(rounds=1, reasoning_workers=1, feedback_mode="real", feedback_seed=0)
        trainer.pool = Mock(exprs=["$close"])
        trainer.pool.utility.return_value = .1
        trainer.initialize, trainer.record, trainer.save = Mock(), Mock(), Mock()
        trainer.select_parents = Mock(return_value=["$close"])
        trainer.reasoning_context, trainer.ask, trainer.prompt = Mock(return_value={}), Mock(), Mock()
        trainer.reason_about = Mock(return_value=dict(expression="$close", mechanisms=[]))
        trainer.evolve = Mock(side_effect=LLMUnavailable("Invalid proposal after all attempts"))
        trainer.train([])
        trainer.pool.replace_parent.assert_not_called()
        trainer.record.assert_any_call("llm_parent_skipped", task="evolution", factor="$close",
                                       error="Invalid proposal after all attempts")
        trainer.record.assert_any_call("update", offspring=0, added=[], utility=.1)
        trainer.save.assert_called_once()
