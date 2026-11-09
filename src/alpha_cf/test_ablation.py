"""Feedback isolation, reproducibility and preset boundaries without market/API calls."""
from copy import deepcopy
import json
import random
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from .ablation import MEASUREMENTS, PRESETS, configure, feedback_view
from .prompt import PROMPT_EVOLUTION, PROMPT_EVOLUTION_UNREVISED, PROMPT_REASONING
from .trainer import AlphaCFTrainer, LLMUnavailable


EPS = dict(delta_ic=0.001, delta_pool=0.0001, distance=0.1)


def evidence():
    return [(f"factor{i}", dict(expression=f"factor{i}", reward=0.03,
        understanding=f"initial{i}", mechanisms=[dict(
            id="m1", factor=f"factor{i}", claim="hypothesis", prediction={
                "delta_ic": "up", "delta_pool": "up", "distance": "up"},
            prediction_error=dict(delta_ic=False, delta_pool=False, distance=False),
            **dict(zip(MEASUREMENTS, values)))]))
        for i, values in enumerate(((0.1, 0.01, 0.8, 0.1, 0.3), (-0.1, -0.01, 0.01, -0.1, -0.8)))]


class FeedbackTests(unittest.TestCase):
    def test_real_is_identity_and_does_not_advance_search_rng(self):
        raw = evidence()
        state = random.getstate()
        self.assertIs(feedback_view(raw, "real", 0, 1, EPS, Mock()), raw)
        self.assertEqual(random.getstate(), state)

    def test_hidden_keeps_hypotheses_but_removes_all_measured_feedback(self):
        raw = evidence()
        original = deepcopy(raw)
        visible = feedback_view(raw, "hidden", 0, 1, EPS, Mock())
        for _, parent in visible:
            row = parent["mechanisms"][0]
            self.assertTrue(all(row[k] is None for k in MEASUREMENTS))
            self.assertTrue(all(v is None for v in row["prediction_error"].values()))
            self.assertEqual(row["claim"], "hypothesis")
            self.assertEqual(parent["reward"], 0.03)
        self.assertEqual(raw, original)

    def test_shuffle_swaps_complete_vectors_and_recomputes_errors(self):
        raw = evidence()
        original = deepcopy(raw)
        state = random.getstate()
        record = Mock()
        visible = feedback_view(raw, "shuffled", 42, 1, EPS, record)
        for i, (_, parent) in enumerate(visible):
            row = parent["mechanisms"][0]
            donor = raw[1-i][1]["mechanisms"][0]
            self.assertEqual([row[k] for k in MEASUREMENTS], [donor[k] for k in MEASUREMENTS])
            self.assertEqual(row["prediction_error"], dict.fromkeys(EPS, i == 0))
            self.assertEqual(row["factor"], f"factor{i}")
            self.assertEqual(record.call_args_list[i].kwargs["source_factor"], f"factor{1-i}")
        self.assertEqual(visible, feedback_view(raw, "shuffled", 42, 1, EPS, Mock()))
        self.assertEqual(raw, original)
        self.assertEqual(random.getstate(), state)

    def test_singleton_and_incompatible_masks_never_fall_back_to_true_feedback(self):
        raw = evidence()
        raw[1][1]["mechanisms"][0]["delta_pool"] = None
        record = Mock()
        visible = feedback_view(raw, "shuffled", 0, 1, EPS, record)
        self.assertTrue(all(row[k] is None for _, p in visible for row in p["mechanisms"] for k in MEASUREMENTS))
        self.assertTrue(all(c.kwargs["fallback"] == "insufficient_compatible_vectors" for c in record.call_args_list))
        self.assertEqual(feedback_view([], "shuffled", 0, 1, EPS, Mock()), [])

    def test_many_vectors_have_no_fixed_points_and_preserve_joint_distribution(self):
        raw = []
        for i in range(20):
            parent = deepcopy(evidence()[0][1])
            row = parent["mechanisms"][0]
            parent["expression"] = row["factor"] = str(i)
            row.update({k: i / 100 for k in MEASUREMENTS})
            raw.append((str(i), parent))
        visible = feedback_view(raw, "shuffled", 9, 4, EPS, Mock())
        before = [tuple(p["mechanisms"][0][k] for k in MEASUREMENTS) for _, p in raw]
        after = [tuple(p["mechanisms"][0][k] for k in MEASUREMENTS) for _, p in visible]
        self.assertCountEqual(before, after)
        self.assertTrue(all(a != b for a, b in zip(before, after)))


class PresetTests(unittest.TestCase):
    def args(self, preset):
        return SimpleNamespace(ablation=preset, feedback_seed=None, seed=7, no_memory=False)

    def test_presets_do_not_change_search_or_selection_flags(self):
        for name, expected in PRESETS.items():
            args = self.args(name)
            configure(args)
            self.assertEqual((args.feedback_mode, args.revise_understanding, args.no_memory), expected)
            self.assertEqual(args.feedback_seed, 7)
            self.assertFalse(getattr(args, "no_pool_selection", False))
            self.assertFalse(getattr(args, "no_cf_evidence", False))
            self.assertFalse(getattr(args, "llm_only", False))

    def test_legacy_flags_cannot_override_named_preset(self):
        args = self.args("full")
        args.no_memory = True
        with self.assertRaisesRegex(ValueError, "legacy"):
            configure(args)
        args.ablation = None
        configure(args)
        self.assertEqual(args.ablation, "legacy")
        self.assertTrue(args.no_memory)

    def test_saved_no_memory_config_can_be_evaluated(self):
        args = self.args("no-memory")
        configure(args)
        args.test_only = "pool_20.json"
        configure(args)
        self.assertTrue(args.no_memory)

    def trainer(self, name, parent):
        trainer = AlphaCFTrainer.__new__(AlphaCFTrainer)
        trainer.args = self.args(name)
        configure(trainer.args)
        trainer.args.no_pool_selection = trainer.args.no_pool_credit = False
        trainer.args.no_cf_evidence = False
        trainer.args.max_nodes, trainer.args.max_depth, trainer.args.max_backtrack = 60, 10, 100
        trainer.memory = {"f0": [dict(parent=parent)]}
        trainer.chain_ids = trainer.factor_ids = {"$close": "f0"}
        trainer.pool = Mock(exprs=["$close"])
        trainer.pool.evaluate.return_value = dict(reward=0.03)
        trainer.pool.utility.return_value = 0.1
        trainer.record = Mock()
        return trainer

    def test_memory_uses_visible_records_and_no_memory_blocks_both_entry_points(self):
        for name, mode in (("no-feedback-revision", "hidden"), ("shuffled-feedback", "shuffled"),
                           ("no-memory", "real"), ("full", "real")):
            parent = feedback_view(evidence(), mode, 7, 1, EPS, Mock())[0][1]
            parent["expression"] = "$close"
            if name != "no-feedback-revision":
                parent["updated_understanding"] = "revised from visible data"
            trainer = self.trainer(name, parent)
            trainer.ask = Mock(return_value=dict(offspring=[]))
            with patch("builtins.print"):
                trainer.evolve(deepcopy(parent), [])
            passed = trainer.ask.call_args.args[1]["historical_memory"]
            previous = trainer.reasoning_context("$close")["previous_understanding"]
            if name == "no-memory":
                self.assertEqual(passed, [])
                self.assertEqual(previous, {})
            else:
                self.assertEqual(passed[0]["parent"], parent)
                key = "understanding" if name == "no-feedback-revision" else "updated_understanding"
                self.assertEqual(previous[key], parent[key])
            self.assertEqual(trainer.prompt("reasoning"), PROMPT_REASONING)
            self.assertEqual(trainer.prompt("evolution"),
                PROMPT_EVOLUTION_UNREVISED if mode == "hidden" else PROMPT_EVOLUTION)

    def test_unrevised_schema_rejects_accidental_revision(self):
        trainer = self.trainer("no-feedback-revision", {})
        trainer.args.llm_attempts, trainer.args.llm_timeout, trainer.args.temperature = 1, 30, 0.5
        trainer.model = "mock"
        trainer.client = Mock()
        def response(body):
            chunk = SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop",
                delta=SimpleNamespace(content=json.dumps(body)))])
            stream = trainer.client.chat.completions.create.return_value
            stream.__enter__ = Mock(return_value=iter([chunk]))
            stream.__exit__ = Mock(return_value=False)
        context = dict(parent=dict(expression="$close", mechanisms=[]), historical_memory=[],
                       existing_expressions=[], selection_policy="shared", limits={})
        response(dict(offspring=[], updated_understanding="must not be accepted"))
        with patch("builtins.print"), self.assertRaisesRegex(LLMUnavailable, "disabled"):
            trainer.ask(PROMPT_EVOLUTION_UNREVISED, context)
        response(dict(offspring=[]))
        self.assertEqual(trainer.ask(PROMPT_EVOLUTION_UNREVISED, context), dict(offspring=[]))

    def test_round_passes_transformed_feedback_to_generation_and_persists_only_that_view(self):
        for name in PRESETS:
            trainer = self.trainer(name, {})
            trainer.args.rounds, trainer.args.reasoning_workers = 1, 1
            trainer.memory = {"f0": [], "f1": []}
            trainer.factor_ids = trainer.chain_ids = {"factor0": "f0", "factor1": "f1"}
            trainer.lineage = []
            trainer.initialize = trainer.save = Mock()
            trainer.select_parents = Mock(return_value=["factor0", "factor1"])
            trainer.reasoning_context = Mock(return_value={})
            raw = evidence()
            trainer.reason_about = Mock(side_effect=[p for _, p in raw])
            def reply(prompt, context):
                if prompt == PROMPT_REASONING:
                    return {}
                result = dict(offspring=[])
                if prompt != PROMPT_EVOLUTION_UNREVISED:
                    result["updated_understanding"] = "Based only on visible feedback"
                return result
            trainer.ask = Mock(side_effect=reply)
            trainer.pool.replace_parent.side_effect = lambda parent, children: dict(
                parent=parent, child=None, candidates=[], outcome="retained", reason="no_offspring",
                parent_score=0., parent_group_score=0., parent_reward=0.03, parent_complexity=1)
            with patch("builtins.print"):
                trainer.train([])
            calls = [c for c in trainer.ask.call_args_list if c.args[0] != PROMPT_REASONING]
            for i, call in enumerate(calls):
                model_parent = call.args[1]["parent"]
                stored = trainer.memory[f"f{i}"][0]["parent"]
                self.assertEqual(stored, model_parent)
                row = stored["mechanisms"][0]
                if name == "no-feedback-revision":
                    self.assertTrue(all(row[k] is None for k in MEASUREMENTS))
                    self.assertNotIn("updated_understanding", stored)
                else:
                    donor = raw[1-i if name == "shuffled-feedback" else i][1]["mechanisms"][0]
                    self.assertEqual([row[k] for k in MEASUREMENTS], [donor[k] for k in MEASUREMENTS])
            self.assertEqual(trainer.pool.replace_parent.call_count, 2)


if __name__ == "__main__":
    unittest.main()
