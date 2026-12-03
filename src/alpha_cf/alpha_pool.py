"""Training signals, paired edit outcomes and the four-term utility critic."""
from copy import copy
from math import tanh
from scipy.special import expit
import random
import numpy as np
import torch
from alphagen.utils.correlation import batch_pearsonr
from alphagen.utils.pytorch_utils import normalize_by_day


SIGNAL_NORMALIZATION = "daily_zscore_v1"


def zscore(value):
    # Double precision avoids overflow/underflow in cross-sectional variance.
    # Nonfinite observations are missing; missing and zero-variance exposures become zero.
    return normalize_by_day(value.double().masked_fill(~value.isfinite(), torch.nan))


def combine(expressions, data, weights):
    signals = torch.stack([zscore(expr.evaluate(data)) for expr in expressions], dim=-1)
    return signals @ torch.as_tensor(weights, dtype=signals.dtype, device=signals.device)


def rank(x):
    # Average tied ranks without the stock-by-stock matrix in batch_spearmanr.
    finite = x.isfinite()
    values, order = x.masked_fill(~finite, torch.inf).sort(dim=1)
    positions = torch.arange(x.shape[1], device=x.device).expand_as(order)
    boundary = values[:, 1:] != values[:, :-1]
    edge = torch.ones_like(values[:, :1], dtype=torch.bool)
    first, last = torch.cat((edge, boundary), 1), torch.cat((boundary, edge), 1)
    starts = torch.where(first, positions, 0).cummax(1).values
    ends = torch.where(last, positions, x.shape[1] - 1).flip(1).cummin(1).values.flip(1)
    return torch.empty_like(x).scatter_(1, order, (starts + ends).to(x.dtype) / 2).masked_fill(~finite, torch.nan)


def spearman(x, y):
    mask = x.isfinite() & y.isfinite()
    x, y = rank(x.masked_fill(~mask, torch.nan)), rank(y.masked_fill(~mask, torch.nan))
    valid = (mask.sum(1) >= 2) & (x.nan_to_num().sum(1) > 0) & (y.nan_to_num().sum(1) > 0)
    for value in (x, y):
        valid &= value.nan_to_num(nan=-torch.inf).amax(1) > value.nan_to_num(nan=torch.inf).amin(1)
    return batch_pearsonr(x, y).clamp(-1, 1).masked_fill(~valid, torch.nan)


def _ols_weights(signals, target):
    """Signed least squares; failures are explicit, never replaced by equal weights."""
    n = signals.shape[0]
    x = signals.permute(1, 2, 0).reshape(-1, n)
    y = target.to(signals).reshape(-1, 1)
    valid = y[:, 0].isfinite() & x.isfinite().all(1)
    if valid.sum() < n + 1:
        raise ValueError("Not enough valid samples for OLS")
    weights = torch.linalg.lstsq(x[valid], y[valid], rcond=1e-15).solution[:, 0]
    if not weights.isfinite().all():
        raise ValueError("OLS produced nonfinite coefficients")
    return weights


class AlphaCFPool:
    def __init__(self, data, target, args):
        self.data, self.target, self.args = data, target, args
        self.exprs, self.cache, self.correlations = [], {}, {}
        self.pool_rank_ics = {}
        self.label_days = spearman(target, target).isfinite()
        if not self.label_days.any():
            raise ValueError("Train labels have no usable cross-sectional variation")

    @torch.no_grad()
    def evaluate(self, expr):
        key = str(expr)
        if key not in self.cache:
            values = []
            for start in range(0, len(self.target), self.args.chunk_size):
                block = copy(self.data)
                block.data = self.data.data[start:self.data.max_backtrack_days + min(start + self.args.chunk_size, len(self.target))]
                value = expr.evaluate(block)
                values.append(value.masked_fill(~value.isfinite(), torch.nan))
            value = torch.cat(values)
            count = value.isfinite().sum(1, keepdim=True)
            signal = (rank(value) / (count - 1).clamp_min(1) - 0.5).masked_fill(count < 2, torch.nan)
            daily = spearman(signal, self.target)
            # Undefined factor IC contributes zero on every usable label day.
            if not daily.isfinite().any():
                raise ValueError("Factor has no usable cross-sectional variation")
            daily = daily[self.label_days].nan_to_num()
            reward = daily.mean().item()
            # A zero mean has no preferred orientation; retain the expression's sign.
            wins = daily > 0 if reward >= 0 else daily < 0
            exposures = zscore(value)
            daily_ic = batch_pearsonr(exposures.masked_fill(~value.isfinite(), torch.nan),
                                      self.target.double())[self.label_days]
            ic, std = daily_ic.mean().item(), daily_ic.std().item()
            icir = ic / std if std > 1e-6 else ic
            cost = (1 - spearman(signal[1:], signal[:-1]).nanmean().item()) / 2
            if not np.isfinite([reward, ic, cost]).all():
                raise ValueError("Factor has no usable cross-sectional variation")
            self.cache[key] = dict(signal=signal, combination_signal=exposures,
                                   reward=reward, ic=ic, icir=icir, cost=cost, wins=wins)
        return self.cache[key]

    def signal(self, expr):
        # Fit, intervention credit and pool updates all use the same z-score exposures.
        return self.evaluate(expr)["combination_signal"]

    def fit(self, exprs):
        """Fit on training exposures and score that same combination."""
        if not exprs:
            return [], 0.0
        signals = torch.stack([self.signal(expr) for expr in exprs])
        weights = _ols_weights(signals, self.target)
        combined = (signals * weights[:, None, None]).sum(0)
        return weights, spearman(combined, self.target).nanmean().item()

    def utility(self, exprs=None):
        members = tuple(self.exprs if exprs is None else exprs)
        if members not in self.pool_rank_ics:
            self.pool_rank_ics[members] = self.fit(members)[1]
        return self.pool_rank_ics[members]

    def initialize(self, candidates):
        if len(candidates) != self.args.pool_capacity or len({str(e) for e in candidates}) != len(candidates):
            raise ValueError(f"Initial pool must contain exactly {self.args.pool_capacity} unique usable factors")
        for expr in candidates:
            self.evaluate(expr)
        self.exprs = list(candidates)
        self.keep(self.exprs)

    def correlation(self, left, right):
        key = frozenset((left, right))
        if key not in self.correlations:
            daily = spearman(self.evaluate(left)["signal"], self.evaluate(right)["signal"])
            corr = daily.abs().nanmean().item()
            self.correlations[key] = corr if np.isfinite(corr) else 1.0
        return self.correlations[key]

    def edit_outcome(self, parent, edited):
        before, after = (self.evaluate(expr) for expr in (parent, edited))
        if self.args.mechanism_level_scalar:
            return dict(delta_ic=after["ic"] - before["ic"], delta_ric=after["reward"] - before["reward"])
        wins, changed = before["wins"], after["wins"]
        return dict(pn=(~changed[wins]).double().mean().item() if wins.any() else None,
                    ps=changed[~wins].double().mean().item() if (~wins).any() else None)

    def peers(self, target):
        return [expr for expr in self.exprs if expr is not target]

    def max_corr(self, expr, peers):
        return max((self.correlation(expr, peer) for peer in peers), default=0.0)

    def score(self, expr, gain, max_corr):
        metrics = self.evaluate(expr)
        terms = (tanh(abs(metrics["ic"]) / self.args.tau_ic), expit(gain / self.args.tau_mc),
                 1 - max_corr, 1 - metrics["cost"])
        return dict(score=float(np.dot(self.args.critic_weights, terms)), pool_credit=gain,
                    terms=dict(zip(("ic", "mc", "div", "to"), terms)))

    def weakest(self):
        if self.args.no_utility_critic:
            return random.choice(self.exprs)
        full = self.utility()

        def leave_one_out(expr):
            peers = self.peers(expr)
            return self.score(expr, full - self.utility(peers), self.max_corr(expr, peers))["score"]

        return min(self.exprs, key=leave_one_out)

    def compete(self, target, candidates):
        peers = self.peers(target)
        use_critic = not self.args.no_utility_critic
        if use_critic:
            base = self.utility(peers)
            incumbent = self.score(target, self.utility() - base, self.max_corr(target, peers))["score"]
        else:
            incumbent = None
        winner, best = target, incumbent
        rows, eligible = [], [target]
        for expr in candidates:
            corr = self.max_corr(expr, peers)
            row = dict(expression=str(expr), max_correlation=corr,
                       eligible=corr <= self.args.correlation_threshold, score=None)
            if row["eligible"]:
                eligible.append(expr)
                if use_critic:
                    row.update(self.score(expr, self.utility(peers + [expr]) - base, corr))
                    if row["score"] > best:
                        winner, best = expr, row["score"]
            rows.append(row)
        if not use_critic:
            winner = random.choice(eligible)
        self.exprs[self.exprs.index(target)] = winner
        return (winner if winner is not target else None), dict(target=str(target), target_score=incumbent, candidates=rows)

    def update(self, families):
        # Settle all local contests first so every selected parent can defend its slot.
        local, global_candidates = [], []
        for parent, children in families:
            refinements = []
            for child in children:
                if child.provenance == "complementary" and self.correlation(child, parent) < self.args.parent_correlation:
                    global_candidates.append((parent, child))
                else:
                    refinements.append(child)
            if refinements:
                local.append((parent, refinements))
        for parent, candidates in local:
            child, decision = self.compete(parent, candidates)
            yield parent, child, dict(route="local", **decision)
        for parent, candidate in global_candidates:
            child, decision = self.compete(self.weakest(), [candidate])
            yield parent, child, dict(route="global", **decision)

    def keep(self, exprs):
        keys = {str(e) for e in exprs}
        self.cache = {k: v for k, v in self.cache.items() if k in keys}

    def to_dict(self):
        weights, utility = self.fit(self.exprs)
        return dict(exprs=[str(e) for e in self.exprs],
                    signal_normalization=SIGNAL_NORMALIZATION,
                    weights=weights.tolist() if self.exprs else [],
                    metrics=[{k: v for k, v in self.evaluate(e).items()
                              if k not in ("signal", "combination_signal", "wins")} for e in self.exprs],
                    utility=utility)
