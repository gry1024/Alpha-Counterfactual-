"""AlphaCREAM: Structural Counterfactual Reasoning for Evolutionary Alpha Mining.

Run from the repository root.
"""
import argparse
from datetime import datetime
import gc
import json
import os
import random
from pathlib import Path
import sys
import subprocess

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from alphagen_qlib.stock_data import StockData
from alphagen.utils.correlation import batch_pearsonr, batch_ret, batch_sharpe_ratio
from alpha_cf.alpha_pool import AlphaCFPool, spearman, zscore
from alpha_cf.expression import parse
from alpha_cf.trainer import AlphaCFTrainer, save_json

SPLITS = {"train": ("2015-01-01", "2021-12-31"),
          "valid": ("2022-01-01", "2022-12-31"), "test": ("2023-05-01", "2026-04-30")}


def load_data(args, split):
    start, end = SPLITS[split]
    calendar = pd.DatetimeIndex(pd.read_csv(Path(args.qlib_path) / "calendars/day.txt", header=None)[0])
    left = calendar.searchsorted(pd.Timestamp(start))
    right = calendar.searchsorted(pd.Timestamp(end), side="right")
    # Keep training labels inside the split. Held-out labels cover every evaluation date.
    future = 0 if split == "train" else args.horizon
    if left < args.max_backtrack or calendar[-1] < pd.Timestamp(end) or right + future > len(calendar):
        raise ValueError(f"Dataset does not cover {split} with the required history and forward returns")
    data = StockData(instrument=args.instrument, start_time=str(calendar[left].date()),
                     end_time=str(calendar[right - 1].date()), max_backtrack_days=args.max_backtrack,
                     max_future_days=future, device=torch.device(args.device), qlib_path=args.qlib_path)
    if not pd.DatetimeIndex(data._dates).equals(calendar[left - args.max_backtrack:right + future]):
        raise ValueError("Loaded dates do not match the trading calendar")
    data.df_bak = None
    close = data.data[data.max_backtrack_days:, 1, :]
    target = close[args.horizon:] / close[:-args.horizon] - 1
    target = target.masked_fill(~target.isfinite() | (close[args.horizon:] <= 0) | (close[:-args.horizon] <= 0), torch.nan)
    print(f"{split}: {len(target)} labelled days, {data.n_stocks} stocks", flush=True)
    return data, target


def release():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def test(args, source):
    if json.loads(source.read_text()).get("split") != "train":
        raise ValueError("Test requires a pool_*.json from training")
    root = Path(__file__).resolve().parent
    metrics_path = source.with_suffix(".metrics.json")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(root / "src"), os.environ.get("PYTHONPATH", "")]))
    subprocess.run([sys.executable, str(root / "run_adaptive_combination.py"),
        "--expressions_file", str(source.resolve()), "--instruments", args.instrument,
        "--qlib-path", args.qlib_path, "--train_end_year", "2021", "--label_days", str(args.horizon), "--cuda", str(args.cuda),
        "--seed", str(args.seed), "--n_factors", str(args.n_factors), "--chunk_size", str(args.chunk_size),
        "--preserve-cuda-visible-devices",
        "--use_weights", "True", "--metrics_file", str(metrics_path.resolve())],
        cwd=root, env=env, check=True)
    round_id = int(source.stem.removeprefix("pool_")) if source.stem.startswith("pool_") else args.rounds
    result_path = source.parent / "res.txt"
    with result_path.open("a", encoding="utf-8") as file:
        for dataset, values in json.loads(metrics_path.read_text()).items():
            file.write(json.dumps(dict(round=round_id, dataset=dataset, **values)) + "\n")
    plot(source.parent)
    print(f"Round {round_id}: Validation/Test metrics -> {result_path}; "
          f"Test curves -> {source.parent / 'adaptive_combination.png'}, "
          f"{source.parent / 'profit_curves.png'}", flush=True)


def plot(log_dir):
    from matplotlib.figure import Figure
    from utils.plot_metrics import plot_metrics

    history = pd.read_json(log_dir / "res.txt", lines=True)
    plot_metrics(history, log_dir / "adaptive_combination.png")
    round_id = history.loc[history["dataset"] == "Test", "round"].iloc[-1]
    figure = Figure(figsize=(8, 4), layout="constrained")
    axis = figure.subplots()
    returns = np.load(log_dir / "ret_s.npy")
    dates = pd.to_datetime(np.load(log_dir / "ret_s_dates.npy"))
    axis.plot(dates, returns.cumsum())
    axis.set(title=f"Test (round {round_id})", ylabel="Cumulative return")
    axis.grid(alpha=0.3)
    axis.tick_params(axis="x", rotation=30)
    figure.savefig(log_dir / "profit_curves.png", dpi=150)


def train(args):
    model_name = os.environ.get("OPENAI_MODEL_NAME", "unknown").replace("/", "_").replace("\\", "_")
    log_dir = Path("data/cf_logs") / f"{datetime.now():%Y%m%d_%H%M%S_%f}_{args.instrument}_{args.seed}_{model_name}"
    log_dir.mkdir(parents=True)
    save_json(log_dir / "args.json", vars(args))
    print(f"Logs: {log_dir}", flush=True)
    data, target = load_data(args, "train")
    pool = AlphaCFPool(data, target, args)
    trainer = AlphaCFTrainer(pool, args, log_dir)
    seeds = json.loads(Path(args.start_pool).read_text())["exprs"]

    def record_round(step):
        release()
        test(args, log_dir / f"pool_{step}.json")

    trainer.train(seeds, on_round=record_round)
    del trainer, pool, data, target
    release()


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
def evaluate_candidates(args):
    """Compare the held-out IC and Sharpe of all distinct proposals (paper §4.4)."""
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instrument", "--instruments", dest="instrument", default="csi300")
    parser.add_argument("--qlib-path")
    parser.add_argument("--start-pool", default="start_pool_simple.json")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--test-only", metavar="POOL_JSON")
    mode.add_argument("--candidates", action="append", nargs=2, metavar=("METHOD", "PATH"),
                      help="Evaluate all proposals from a run directory or a text file (paper §4.4)")
    parser.add_argument("--output", default="factor_metrics.csv", help="Candidate metrics CSV")
    scalar = parser.add_mutually_exclusive_group()
    scalar.add_argument("--factor-level-scalar-only", action="store_true", help="Revise from parent IC, RIC and ICIR")
    scalar.add_argument("--mechanism-level-scalar", "--scalar-delta-only", action="store_true",
                        help="Show the change in training IC and RIC for each edit")
    parser.add_argument("--shuffled-feedback", action="store_true", help="Permute edit outcomes within each round")
    parser.add_argument("--no-ast-tags", "--no-memory", action="store_true", help="Use only current-round evidence")
    parser.add_argument("--no-utility-critic", "--no-pool-selection", action="store_true",
                        help="Select randomly at eligible pool slots")
    parser.add_argument("--critic-weights", nargs=4, type=float, default=[.25] * 4, metavar=("IC", "MC", "DIV", "TO"))
    parser.add_argument("--sensitivity", nargs=2, metavar=("TERM", "WEIGHT"),
                        help="Set one of ic, mc, div, to and rescale the other three proportionally (paper §4.5)")
    parser.add_argument("--reasoning-workers", "--diagnosis-workers", dest="reasoning_workers", type=int, default=5)
    for name, default in dict(seed=0, cuda=0, rounds=20, parents=10,
                              pool_capacity=50, horizon=20,
                              max_nodes=60, max_depth=10, max_backtrack=100, chunk_size=64,
                              llm_timeout=600, llm_attempts=5, llm_retry_wait=5, llm_max_tokens=65536, n_factors=20).items():
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=default, dest=name)
    for name, default in dict(tau_ic=0.05, tau_mc=0.001, parent_correlation=0.5, correlation_threshold=0.8, temperature=0.5).items():
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=default, dest=name)
    args = parser.parse_args()
    source = args.test_only
    if source:
        saved = json.loads(Path(source).read_text())
        config = saved.get("args") or json.loads((Path(source).parent / "args.json").read_text())
        for name in ("instrument", "seed", "horizon", "n_factors", "chunk_size"):
            if name in config:
                setattr(args, name, config[name])
        args.qlib_path = args.qlib_path or config.get("qlib_path")
    variants = ("factor_level_scalar_only", "mechanism_level_scalar", "shuffled_feedback", "no_ast_tags", "no_utility_critic")
    args.ablation = "+".join(name.replace("_", "-") for name in variants if getattr(args, name)) or "full"
    weights = np.asarray(args.critic_weights)
    if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        parser.error("Critic weights must be finite, nonnegative and have a positive sum")
    weights = weights / weights.sum()
    if args.sensitivity:
        term, level = args.sensitivity
        try:
            index = ("ic", "mc", "div", "to").index(term)
            value = float(level)
        except ValueError:
            parser.error("Use --sensitivity {ic,mc,div,to} WEIGHT")
        if not 0 <= value <= 1 or weights[index] == 1:
            parser.error("Sensitivity requires a weight in [0, 1] and a nonzero remaining weight")
        weights *= (1 - value) / (1 - weights[index])
        weights[index] = value
    args.critic_weights = weights.tolist()
    if args.rounds < 0 or min(args.parents,
            args.pool_capacity, args.horizon, args.chunk_size, args.n_factors, args.reasoning_workers, args.llm_timeout, args.llm_attempts, args.llm_retry_wait, args.llm_max_tokens) < 1:
        parser.error("Invalid counts")
    if not (0 <= args.parent_correlation <= 1 and 0 <= args.correlation_threshold <= 1
            and args.tau_ic > 0 and args.tau_mc > 0):
        parser.error("Correlation cutoffs must be in [0, 1] and temperatures must be positive")
    load_dotenv(Path(__file__).resolve().parent / ".env", override=True)
    args.device = f"cuda:{args.cuda}" if args.cuda >= 0 and torch.cuda.is_available() else "cpu"
    env_key = "QLIB_PATH_SP500" if args.instrument == "sp500" else "QLIB_PATH_CN"
    default = "data/qlib_data/us_data_qlib_latest" if args.instrument == "sp500" else "data/qlib_data/cn_data_rolling"
    args.qlib_path = str(Path(args.qlib_path or os.environ.get(env_key) or default).resolve())
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.test_only:
        test(args, Path(args.test_only).resolve())
    elif args.candidates:
        methods = [method for method, _ in args.candidates]
        if "AlphaCREAM" not in methods or len(methods) < 2 or len(methods) != len(set(methods)):
            parser.error("Supply AlphaCREAM and at least one distinct baseline")
        args.max_nodes = args.max_depth = float("inf")  # Baselines use their own formula limits.
        evaluate_candidates(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
