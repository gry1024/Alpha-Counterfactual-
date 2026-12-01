"""Control which intervention outcomes the generator and its lineage can see."""
from copy import deepcopy
import random


PRESETS = ("full", "scalar-delta-only", "no-commit", "shuffled-feedback", "no-memory",
           "no-pool-selection", "no-feedback-revision")


def configure(args):
    flags = ("no_cf_evidence", "no_prediction", "no_memory", "no_pool_selection", "llm_only", "no_pool_credit")
    custom = any(getattr(args, name, False) for name in flags)
    if args.ablation and custom:
        raise ValueError("Use a named ablation or individual removal flags separately")
    args.ablation = args.ablation or ("custom" if custom else "full")
    args.no_prediction |= args.ablation == "no-commit"
    args.no_memory |= args.ablation == "no-memory"
    args.no_pool_selection |= args.ablation == "no-pool-selection"
    args.feedback_mode = {"scalar-delta-only": "scalar", "shuffled-feedback": "shuffled",
                          "no-feedback-revision": "hidden"}.get(args.ablation, "real")
    if args.no_cf_evidence:
        args.feedback_mode = "hidden"
    if args.feedback_seed is None:
        args.feedback_seed = args.seed


def feedback_view(evidence, mode, seed, step, record):
    """Raw audit events stay in the log; only this view is used for generation and memory."""
    visible = [(expr, deepcopy(parent)) for expr, parent in evidence]
    rows = [row for _, parent in visible for row in parent["mechanisms"]]
    if mode == "shuffled":
        # A random cycle has no fixed points. Shuffle PN and PS together.
        groups = {}
        for i, row in enumerate(rows):
            mask = (row.get("pn") is not None, row.get("ps") is not None)
            groups.setdefault(mask, []).append(i)
        rng = random.Random(f"{seed}:{step}")
        donors = {}
        for group in groups.values():
            if len(group) > 1:
                rng.shuffle(group)
                donors.update(zip(group, group[1:] + group[:1]))
        pairs = [(row.get("pn"), row.get("ps")) for row in rows]
    for i, row in enumerate(rows):
        if mode != "scalar":
            row.pop("delta_win_rate", None)
        if mode in ("hidden", "scalar"):
            row.pop("pn", None)
            row.pop("ps", None)
        elif mode == "shuffled":
            donor = donors.get(i)
            row["pn"], row["ps"] = pairs[donor] if donor is not None else (None, None)
            record("feedback_shuffle", factor=row["factor"], edit=row["id"],
                   source=(rows[donor]["factor"], rows[donor]["id"]) if donor is not None else None)
    return visible
