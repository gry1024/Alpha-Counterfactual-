"""One combination-signal transform shared by CF fitting and evaluation."""
import torch
from alphagen.utils.pytorch_utils import normalize_by_day


SIGNAL_NORMALIZATION = "daily_zscore_v1"


def zscore(value):
    # Double precision avoids overflow/underflow in cross-sectional variance.
    # Nonfinite observations are missing; missing and zero-variance exposures become zero.
    return normalize_by_day(value.double().masked_fill(~value.isfinite(), torch.nan))


def combine(expressions, data, weights):
    signals = torch.stack([zscore(expr.evaluate(data)) for expr in expressions], dim=-1)
    return signals @ torch.as_tensor(weights, dtype=signals.dtype, device=signals.device)
