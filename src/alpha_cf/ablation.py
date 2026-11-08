"""Controlled feedback ablations; pool selection and real measurements stay shared."""
from copy import deepcopy
import math
import random


PRESETS = {
    "full": ("real", True, False),
    "no-feedback-revision": ("hidden", False, False),
    "shuffled-feedback": ("shuffled", True, False),
    "no-memory": ("real", True, True),
}
MEASUREMENTS = ("delta_ic", "delta_pool", "distance", "coverage_change", "common_rank_correlation")
LEGACY_FLAGS = ("no_cf_evidence", "no_pool_credit", "no_memory", "no_pool_selection", "no_prediction", "llm_only")


def configure(args):
    legacy = any(getattr(args, key, False) for key in LEGACY_FLAGS)
    # Old launch commands remain reproducible, but cannot silently override a named preset.
    if args.ablation is not None and args.ablation != "legacy" and legacy:
        # Saved no-memory runs already contain the resolved flag during --test-only.
        if not (getattr(args, "test_only", None) and args.ablation == "no-memory"
                and all(not getattr(args, k, False) for k in LEGACY_FLAGS if k != "no_memory")):
            raise ValueError("--ablation cannot be combined with legacy removal flags")
    args.ablation = args.ablation or ("legacy" if legacy else "full")
    if args.ablation == "legacy":
        args.feedback_mode, args.revise_understanding = "real", not getattr(args, "no_prediction", False)
    else:
        args.feedback_mode, args.revise_understanding, args.no_memory = PRESETS[args.ablation]
    if args.feedback_seed is None:
        args.feedback_seed = args.seed


def feedback_view(evidence, mode, seed, step, eps, record):
    """Return only model-visible parents. Raw evidence stays untouched in mechanism logs.

    Shuffle complete vectors within equal validity masks using a random single cycle
    (Sattolo), so no intervention receives its own vector. A singleton is hidden,
    never replaced by its real result. This RNG does not advance search randomness.
    """
    if mode == "real":
        return evidence
    if mode not in ("hidden", "shuffled"):
        raise ValueError(f"Unknown feedback mode: {mode}")
    visible = [(expr, deepcopy(parent)) for expr, parent in evidence]
    rows = [row for _, parent in visible for row in parent["mechanisms"]]
    raw = [row for _, parent in evidence for row in parent["mechanisms"]]
    donors, groups = {}, {}
    if mode == "shuffled":
        for i, row in enumerate(raw):
            mask = tuple(k for k in MEASUREMENTS if row.get(k) is not None and math.isfinite(row[k]))
            if "delta_ic" in mask:
                groups.setdefault(mask, []).append(i)
        rng = random.Random(f"cf-feedback:{seed}:{step}")
        for indices in groups.values():
            if len(indices) < 2:
                continue
            shuffled = indices.copy()
            for i in range(len(shuffled) - 1, 0, -1):
                j = rng.randrange(i)
                shuffled[i], shuffled[j] = shuffled[j], shuffled[i]
            donors.update(zip(indices, shuffled))
    for i, row in enumerate(rows):
        source = raw[donors[i]] if i in donors else {}
        for key in MEASUREMENTS:
            row[key] = source.get(key)
        if "prediction" in row:
            row["prediction_error"] = {
                key: None if row[key] is None else row["prediction"][key] != (
                    "up" if row[key] > band else "down" if row[key] < -band else "flat")
                for key, band in eps.items()}
        record("feedback_view", factor=row["factor"], mechanism_id=row["id"], mode=mode,
               source_factor=source.get("factor"), source_id=source.get("id"),
               fallback="insufficient_compatible_vectors" if mode == "shuffled" and i not in donors else None,
               visible=row)
    return visible
