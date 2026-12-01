"""Slot selection uses the same eligible signals in scored and random ablations."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from .alpha_pool import AlphaCFPool
from .expression import parse


class SelectionTests(unittest.TestCase):
    def setUp(self):
        args = SimpleNamespace(max_nodes=60, max_depth=10, max_backtrack=100, no_pool_selection=False,
                               correlation_threshold=.8, alpha=1, beta=160, gamma=.4, cost_weight=.4)
        self.parent, self.peer, self.simple, self.better, self.blocked = [
            parse(text, args) for text in ("Add($close,0.0)", "$volume", "$close", "$open", "$high")]
        self.pool = AlphaCFPool.__new__(AlphaCFPool)
        self.pool.args, self.pool.exprs = args, [self.parent, self.peer]
        self.pool.equivalent = lambda a, b: a is b or {str(a), str(b)} == {"$close", "Add($close,0.0)"}
        self.pool.evaluate = lambda e: dict(ic=.3 if e is self.better else .1, cost=.2)
        self.pool.utility = Mock(return_value=.1)
        self.pool.correlation = lambda a, b, absolute: .9 if a is self.blocked else .2

    def test_equivalent_parent_is_simplified_even_with_zero_pool_gain(self):
        result = self.pool.replace_parent(self.parent, [self.simple, self.blocked])
        self.assertEqual(result["child"], str(self.simple))
        self.assertFalse(result["candidates"][1]["eligible"])

    def test_candidate_can_win_on_composite_score_at_equal_pool_utility(self):
        result = self.pool.replace_parent(self.parent, [self.better, self.blocked])
        self.assertEqual(result["child"], str(self.better))
        self.assertEqual(result["candidates"][0]["pool_credit"], 0.)

    def test_random_choice_is_over_eligible_representatives_including_incumbent(self):
        self.pool.args.no_pool_selection = True
        with patch("alpha_cf.alpha_pool.random.choice", side_effect=lambda indices: indices[0]) as draw:
            result = self.pool.replace_parent(self.parent, [self.better, self.blocked])
        self.assertEqual(set(draw.call_args.args[0]), {0, 1})
        self.assertIsNone(result["parent_score"])
        self.pool.utility.assert_not_called()
