"""Signed RankIC, direct seed loading and per-parent replacement."""
from copy import copy
import random
import numpy as np
import torch
from alphagen.utils.correlation import batch_pearsonr
from .expression import complexity
from .normalization import SIGNAL_NORMALIZATION, zscore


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


def _ols_weighted_signal(signals, target, nan_to_num=0.0):
    if signals.shape[0] == 0:
        return None
    weights = _ols_weights(signals, target)
    return torch.nan_to_num((signals * weights[:, None, None]).sum(0), nan=nan_to_num)


class AlphaCFPool:
    def __init__(self, data, target, args):
        self.data, self.target, self.args = data, target, args
        self.exprs, self.cache = [], {}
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
            ic = batch_pearsonr(exposures.masked_fill(~value.isfinite(), torch.nan),
                                self.target.double())[self.label_days].mean().item()
            cost = (1 - spearman(signal[1:], signal[:-1]).nanmean().item()) / 2
            if not np.isfinite([reward, ic, cost]).all():
                raise ValueError("Factor has no usable cross-sectional variation")
            self.cache[key] = dict(signal=signal, combination_signal=exposures,
                                   reward=reward, ic=ic, cost=cost, wins=wins)
        return self.cache[key]

    def signal(self, expr):
        # Fit, intervention credit and pool updates all use the same z-score exposures.
        return self.evaluate(expr)["combination_signal"]

    def score_signals(self, signals):
        shape = signals.shape
        target = self.target.expand_as(signals).flatten(0, 1)
        daily = spearman(signals.flatten(0, 1), target).reshape(shape[:2])
        return daily.nanmean(1)

    def utility(self, exprs=None):
        exprs = self.exprs if exprs is None else exprs
        if not exprs:
            return 0.0
        signals = torch.stack([self.signal(expr) for expr in exprs])  # [N, T, S]
        combined = _ols_weighted_signal(signals, self.target)
        if combined is None:
            return 0.0
        return self.score_signals(combined.unsqueeze(0))[0].item()

    def initialize(self, candidates):
        if len(candidates) != self.args.pool_capacity or len({str(e) for e in candidates}) != len(candidates):
            raise ValueError(f"Initial pool must contain exactly {self.args.pool_capacity} unique usable factors")
        for expr in candidates:
            self.evaluate(expr)
        self.exprs = list(candidates)
        self.keep(self.exprs)

    def correlation(self, left, right, absolute=False):
        daily = spearman(self.evaluate(left)["signal"], self.evaluate(right)["signal"])
        return (daily.abs() if absolute else daily).nanmean().item()

    def rank_equivalent(self, left, right):
        x, y = (self.evaluate(expr)["signal"] for expr in (left, right))
        return torch.equal(x.isfinite(), y.isfinite()) and (
            torch.allclose(x, y, rtol=0, atol=1e-6, equal_nan=True)
            or torch.allclose(x, -y, rtol=0, atol=1e-6, equal_nan=True))

    def equivalent(self, left, right):
        # Equal rankings alone do not imply interchangeable z-score regressors.
        x, y = self.signal(left), self.signal(right)
        return self.rank_equivalent(left, right) and (
            torch.allclose(x, y, rtol=0, atol=1e-6)
            or torch.allclose(x, -y, rtol=0, atol=1e-6))

    def edit_outcome(self, parent, edited):
        """Paired daily wins on the same training dates, oriented once per formula."""
        before = self.evaluate(parent)["wins"]
        after = self.evaluate(edited)["wins"]
        return dict(pn=(~after[before]).double().mean().item() if before.any() else None,
                    ps=after[~before].double().mean().item() if (~before).any() else None,
                    delta_win_rate=(after.double() - before.double()).mean().item())

    def replace_parent(self, parent, offspring):
        index = next(i for i, expr in enumerate(self.exprs) if str(expr) == str(parent))
        peers = self.exprs[:index] + self.exprs[index + 1:]
        existing = {str(expr) for expr in self.exprs}
        children = {str(expr): expr for expr in offspring if str(expr) not in existing}
        members = [parent, *children.values()]
        random_admission = self.args.no_pool_selection
        base_utility = None if random_admission else self.utility()
        rows = []
        for i, expr in enumerate(members):
            metrics = self.evaluate(expr)
            correlations = [self.correlation(expr, peer, absolute=True) for peer in peers]
            max_corr = max((c if np.isfinite(c) else 1.0 for c in correlations), default=0.0)
            # A simpler equivalent may take the parent's place even if its slot
            # already exceeds the peer cap. The cap applies to new signals.
            eligible = i == 0 or max_corr <= self.args.correlation_threshold or self.equivalent(expr, parent)
            row = dict(expression=str(expr), complexity=complexity(expr),
                       max_correlation=max_corr, eligible=eligible, score=None)
            if eligible and not random_admission:
                credit = self.utility(peers + [expr]) - base_utility if i else 0.0
                row.update(pool_credit=credit, ic=metrics["ic"], cost=metrics["cost"])
                row["score"] = (self.args.alpha * abs(metrics["ic"]) + self.args.beta * credit +
                                self.args.gamma * (1 - max_corr) + self.args.cost_weight * (1 - metrics["cost"]))
                if not np.isfinite(row["score"]):
                    raise ValueError("Nonfinite pool selection score")
            rows.append(row)

        representatives = []
        for i in sorted(range(len(members)), key=lambda j: rows[j]["complexity"]):
            if rows[i]["eligible"] and not any(self.equivalent(members[i], members[j]) for j in representatives):
                representatives.append(i)
        for i, row in enumerate(rows):
            row["representative"] = i in representatives
        if random_admission:
            best = random.choice(representatives)
        else:
            best = max(representatives, key=lambda i: (rows[i]["score"], -rows[i]["complexity"]))
        self.exprs[index] = members[best]
        return dict(parent=str(parent), parent_score=rows[0]["score"], child=str(members[best]) if best else None,
                    outcome="replaced" if best else "retained", candidates=rows[1:])

    def keep(self, exprs):
        keys = {str(e) for e in exprs}
        self.cache = {k: v for k, v in self.cache.items() if k in keys}

    def to_dict(self):
        # Store actual OLS weights from the same regression the pool utility uses,
        # so the saved JSON reflects the in-sample combination that produced U(P).
        signals = torch.stack([self.signal(e) for e in self.exprs]) if self.exprs else None
        weights = _ols_weights(signals, self.target) if self.exprs else None
        combined = (signals * weights[:, None, None]).sum(0) if self.exprs else None
        return dict(exprs=[str(e) for e in self.exprs],
                    signal_normalization=SIGNAL_NORMALIZATION,
                    weights=weights.tolist() if self.exprs else [],
                    metrics=[{k: v for k, v in self.evaluate(e).items()
                              if k not in ("signal", "combination_signal", "wins")} for e in self.exprs],
                    utility=self.score_signals(combined.unsqueeze(0))[0].item() if self.exprs else 0.0)
