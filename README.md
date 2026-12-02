# AlphaCREAM: Counterfactual Reasoning for Evolutionary Alpha Mining

[](#alphacream-counterfactual-reasoning-for-evolutionary-alpha-mining)



[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) [![Python 3.11+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/release/python-3100/) [![PDM](https://img.shields.io/badge/PDM-managed-blueviolet)](https://pdm-project.org)

This repository contains the official implementation of **AlphaCREAM**, a closed-loop alpha mining pipeline that uses structural counterfactual reasoning to attribute predictive mechanisms inside factors and evolves new factors at the mechanism level.

🎯 Overview
-----------

[](#-overview)

The search starts from 50 seed formulas. In each training round:

1. For each selected parent the model proposes up to five local edits and ranks them by expected necessity and sufficiency. An edit removes one operator or changes one feature, window, or operator.
2. The parent and its edited variants run on the same trading days. Each formula is oriented by its own mean training RankIC. PN measures the share of parent wins lost after the edit, and PS the share of parent losses recovered. Faithfulness is the mean Spearman agreement between the two predicted and observed rankings. An empty conditioning set or undefined rank correlation is recorded as null.
3. The model sees the tested edits and the history of the parent lineage and proposes up to five offspring. Equivalent signals reduce to the smallest formula. Slot selection uses standalone absolute IC, marginal pool RankIC, diversity, and signal stability. Its scores stay in the audit log.

Run the full model with `python train_cf.py`. For the five CSI300 ablations in §4.3, run each command separately.

```bash
python train_cf.py --scalar-delta-only
python train_cf.py --no-commit          # also accepts the v2 spelling --no-prediction
python train_cf.py --shuffled-feedback
python train_cf.py --no-memory
python train_cf.py --no-pool-selection
```

The switches can also be combined. For example, `python train_cf.py --no-commit --no-memory` disables both advance rankings and lineage memory. The original design notes in `idea.md` and `plans/` document the earlier main-branch method.

👉 Quick Start
--------------

[](#-quick-start-of-alphacream)

### Dependency Installation

[](#dependency-installation)

```bash
pdm install
```

PDM pins Python 3.11 and resolves all expression, data, and OpenAI-compatible client dependencies.

### Dataset Retrieval

[](#dataset-retrieval)

Download CN data in Qlib format from [investment_data](https://github.com/chenditc/investment_data), and extract it as the base dataset:

```bash
wget https://github.com/chenditc/investment_data/releases/latest/download/qlib_bin.tar.gz
mkdir -p data/qlib_data/cn_data
tar -zxvf qlib_bin.tar.gz -C data/qlib_data/cn_data --strip-components=1
rm -f qlib_bin.tar.gz
```

Then fetch daily market data from BaoStock, adjust prices and volume, compute VWAP, and export Qlib binary files to `data/qlib_data/cn_data_rolling`. The script also copies index constituent files from the base dataset and extends their latest end dates; it does not refresh historical membership changes.

```bash
PYTHONPATH=src python -m data_collection.fetch_baostock_data
```

CN runs use `data/qlib_data/cn_data_rolling`; US runs require a separately prepared Qlib dataset at `data/qlib_data/us_data_qlib_latest`. For `train_cf.py`, override the path with `--qlib-path` or `QLIB_PATH_CN` / `QLIB_PATH_SP500`.

### Run AlphaCREAM

[](#run-alphacream)

#### Factor Evolution

1. Configure your model in `.env` (`OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL_NAME`).
2. Choose the instrument via `--instrument` (default `csi300`).
3. Run the pipeline:

```bash
python train_cf.py --instrument csi300 --rounds 20
```

Logs are saved under `data/cf_logs/<timestamp>_<instrument>_<seed>_<model_name>`, using `OPENAI_MODEL_NAME`; `/` and `\` in model names become `_`.

#### Factor Combination

After search, each saved pool (rounds 0–20 by default) is evaluated on Validation (2022) and Test (2023-05-01–2026-04-30) using its frozen training weights. Metrics go to `pool_<round>.metrics.json` and `res.txt`. `adaptive_combination.png` tracks both splits across rounds; `profit_curves.png` shows their latest cumulative returns. Evaluation does not affect search or pool updates.

To re-evaluate a saved pool:

```bash
python run_adaptive_combination.py \
    --expressions_file data/cf_logs/<run>/pool_<rounds>.json \
    --instruments csi300 \
    --train_end_year 2021 \
    --seed 0 \
    --use_weights True
```

For the candidate distribution in §4.4, provide the AlphaCREAM run directory and the complete, executable proposals from each baseline (one formula per line, including rejected proposals). The script writes one row per method and distinct factor and reports the share above both pooled baseline validation cutoffs. For §4.5 use the Test IC for each saved round in `res.txt`.

```bash
python train_cf.py --cuda -1 \
    --candidates AlphaCREAM "data/cf_logs/<run>" \
    --candidates AlphaSAGE sage_candidates.txt \
    --candidates AlphaPROBE probe_candidates.txt
```

## Baseline 运行方式


**Alpha158：固定等权主基线**
```bash
PYTHONPATH=src:. python src/alpha158/run.py --instruments "$market"
```

仅保留训练方向等权，输出到 `data/alpha158_logs/<market>_equal_weight/`；三个市场主表、收益曲线及论文统一采用等权结果；该协议为查看 Test 对照后的作者指定变更。详见 [Alpha158 说明](src/alpha158/README.md)。

**LightGBM（AlphaSAGE 配置）：**

```bash
PYTHONPATH=src:. python train_lightgbm.py --instruments "$market" --threads 2
```

使用 OHLCV 日变化率的 1–59 日滞后特征（295 维），Train / Validation 标签均做日截面标准化，按 Validation RMSE 选最佳轮数后固定预测；Train 为 2015–2021，Validation 为 2022，Test 为 2023-05-01 至 2026-04-30。输出模型、指标、收益及日期到 `data/lightgbm_logs/$market/`。

**XGBoost（AlphaSAGE 配置）：**

```bash
PYTHONPATH=src:. python train_xgboost.py --instruments "$market" --threads 2
```

与 LightGBM 共用 295 维特征、标签标准化和数据划分，显式训练 100 轮，并使用 Validation RMSE 最优轮数预测。输出到 `data/xgboost_logs/$market/`；可加 `--feature-cache data/lightgbm_logs/$market/features.npy` 复用已有特征。

**AlphaGen（PPO）：**

```bash
python train_ppo.py --instruments "$market" --pool 20 --steps 200000 --seed 0
```

因子池：`data/ppo_logs/pool_20/<run>/<run>/*_steps_pool.json`。

**AlphaSAGE（GFlowNet）：**

```bash
python train_gfn.py --instrument "$market" 
    --seed 0 \
    --pool_capacity 50 \
    --n_episodes 10000 \
    --log_freq 500 \
    --update_freq 64 \
    --encoder_type gnn \
    --entropy_coef 0.01 \
    --entropy_temperature 1.0 \
    --mask_dropout_prob 1.0 \
    --ssl_weight 1.0 \
    --nov_weight 0.3 \
    --weight_decay_type linear \
    --final_weight_ratio 0.0
```

因子池：`data/gfn_logs/pool_50/<run>/pool_9999.json`。

**AlphaPROBE：** 在 `.env` 配置 `OPENAI_API_KEY`、`OPENAI_BASE_URL`；

```bash
python train_knowledge.py --instruments "$market" --seed 0
```

因子池：`data/knowledge_logs/pool_50/<run>/pool_<iteration>.json`。

**已有因子池回测：** 将 `pool` 换成要评价的 JSON 路径。

```bash
python run_adaptive_combination.py \
    --expressions_file "$pool" \
    --instruments "$market" \
    --seed 0 \
    --use_weights True \
    --n_factors 20 
```

AlphaGen、AlphaCREAM需使用`--use_weights True`。
输出收益到因子池同目录的 `ret_s.npy` 。Test 为 2023-05-01 至 2026-04-30。

**绘制已登记实验的收益曲线：**

```bash
python plot_profit_curve.py
```

需在 `plot_profit_curve.py` 登记 `ret_s.npy` 路径。输出各市场的 PNG 与 PDF；参考 AlphaSAGE 图（`img/backtest.png`）的横向布局、衬线字体及柔和配色，不显示市场标题，Ours 为柔和红色实线，指数为黑色虚线。所有曲线统一采用 7 个交易日的居中三角加权平滑，仅用于展示，保留首尾值；原始收益文件及统计计算不变。`SMOOTH_WINDOW=1` 可关闭平滑。

