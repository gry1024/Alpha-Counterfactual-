"""Out-of-sample IC and Sharpe of distinct proposed factors (paper §4.4)."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from alphagen.utils.correlation import batch_pearsonr, batch_ret, batch_sharpe_ratio
from alpha_cf.alpha_pool import spearman
from alpha_cf.expression import parse
from alpha_cf.normalization import zscore
from train_cf import SPLITS, load_data


def candidates(source):
    if source.is_file():
        # One executable proposal per line, including those rejected by pool selection.
        yield from filter(None, map(str.strip, source.read_text().splitlines()))
        return
    for path in sorted(source.glob("round_*.jsonl")):
        with path.open() as log:
            for line in log:
                event = json.loads(line)
                if event["event"] == "candidate":
                    yield event["expression"]


@torch.no_grad()
def evaluate(args):
    splits = {name: load_data(args, name) for name in SPLITS}
    train_data, train_target = splits["train"]
    held_out = {}
    for name in ("valid", "test"):
        data, target = splits[name]
        close = data.data[data.max_backtrack_days:, 1, :]
        returns = (close[1:] / close[:-1] - 1)[:len(target)]
        valid = (close[1:] > 0) & (close[:-1] > 0)
        held_out[name] = data, target, returns.masked_fill(~valid[:len(target)] | ~returns.isfinite(), torch.nan)

    rows = []
    for method, path in args.candidates:
        seen = set()
        for text in candidates(Path(path)):
            expr = parse(text, args)
            if str(expr) in seen:
                continue
            seen.add(str(expr))
            train_signal = expr.evaluate(train_data)[:len(train_target)]
            train_ic = spearman(train_signal, train_target)
            if not train_ic.isfinite().any():
                continue
            sign = 1 if train_ic.nan_to_num().mean() >= 0 else -1
            row = dict(method=method, expression=str(expr), orientation=sign)
            for name, (data, target, returns) in held_out.items():
                signal = sign * expr.evaluate(data)[:len(target)]
                signal = signal.masked_fill(~signal.isfinite(), torch.nan)
                scores = zscore(signal).masked_fill(~signal.isfinite(), torch.nan)
                row[name + "_ic"] = batch_pearsonr(scores, target.double()).nan_to_num().mean().item()
                row[name + "_sharpe"] = batch_sharpe_ratio(batch_ret(signal, returns)).item()
            rows.append(row)
    results = pd.DataFrame(rows)
    methods = {name for name, _ in args.candidates}
    if results.empty or set(results["method"]) != methods:
        raise ValueError("Each method needs at least one executable candidate with a training signal")
    baselines = results[results["method"] != "AlphaCREAM"]
    ic, sharpe = baselines[["valid_ic", "valid_sharpe"]].quantile(.75)
    results["above_both"] = (results.test_ic > ic) & (results.test_sharpe > sharpe)
    results.to_csv(args.output, index=False)
    print(f"Validation cutoffs: IC={ic:.6f}, Sharpe={sharpe:.6f}")
    print(results.groupby("method").above_both.agg(["count", "sum", "mean"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", action="append", nargs=2, metavar=("METHOD", "PATH"), required=True)
    parser.add_argument("--instrument", default="csi300")
    parser.add_argument("--qlib-path", default="data/qlib_data/cn_data_rolling")
    parser.add_argument("--output", type=Path, default=Path("factor_metrics.csv"))
    parser.set_defaults(device="cpu", horizon=20, max_backtrack=100, max_nodes=float("inf"), max_depth=float("inf"))
    args = parser.parse_args()
    names = [method for method, _ in args.candidates]
    if len(names) != len(set(names)) or "AlphaCREAM" not in names or len(names) < 2:
        parser.error("Supply AlphaCREAM and at least one distinct baseline")
    evaluate(args)
