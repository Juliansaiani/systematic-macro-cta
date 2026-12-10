# Systematic Macro CTA

A fixed-rule trend-following strategy across **22 ETF proxies** for equities, bonds, FX, and commodities, evaluated from **5 June 2015 to 31 December 2024** (`2,410` sessions).

The experiment compares daily and monthly signal updates with daily risk scaling. **Monthly updates reduce annual turnover from 40.1x to 23.8x NAV and increase net Sharpe from 0.40 to 0.43 at 5 bps.**

## Full-sample results (2015–2024)

Both schedules are evaluated over the same period, before and after transaction costs:

| Signal Cadence | Cost Assumption | Total Return | CAGR | Annual Vol | Sharpe | Max Drawdown | Annual Turnover |
|:---|:---|---:|---:|---:|---:|---:|---:|
| **Daily expanding** | 0 bps (Gross) | +85.62% | +6.68% | 13.55% | 0.55 | -20.31% | 40.2x NAV |
| **Daily expanding** | **5 bps (Net)** | **+53.20%** | **+4.56%** | **13.55%** | **0.40** | **-22.51%** | **40.1x NAV** |
| **Monthly rolling (21d signal)** | 0 bps (Gross) | +80.85% | +6.39% | 13.77% | 0.52 | -20.23% | 23.8x NAV |
| **Monthly rolling (21d signal)** | **5 bps (Net)** | **+61.40%** | **+5.13%** | **13.78%** | **0.43** | **-21.60%** | **23.8x NAV** |

- **Short reversals:** During shorter equity pullbacks where trend signals lag or reverse quickly (e.g., Q4 2018), trend-following does not guarantee positive returns; its value lies in sustained directional repricing rather than all short-term dips.

All full-sample rows are logged in [metrics.csv](artifacts/metrics.csv).

![Full-Sample Cumulative Performance (2015–2024)](artifacts/full_sample.png)

## Selected market episodes

Across the three selected macro dislocation episodes where persistent directional moves occurred across rates, commodities, or equities, the daily model delivered positive net returns:

| Selected Episode | Start | End | Daily Trend (Net 5 bps) | Daily Trend (Gross) | Global 60/40 | Equity Basket |
|:---|---:|---:|---:|---:|---:|---:|
| **China / Oil Shock** | 2015-08-03 | 2016-02-29 | **+5.48%** | +7.00% | -6.39% | -13.49% |
| **COVID-19 Crash** | 2020-02-03 | 2020-03-31 | **+4.22%** | +4.79% | -10.17% | -19.56% |
| **2022 Global Rate Shock** | 2022-01-03 | 2022-12-30 | **+26.51%** | +28.38% | -16.87% | -17.43% |

Over 2020–2022, daily trend returns **+48.87% net** (Sharpe **0.96**, max drawdown **11.76%**), versus +11.30% for equities and +3.26% for global 60/40. Monthly trend returns +39.78% net (Sharpe 0.81).

![Systematic Macro CTA Stress Episode Summary](artifacts/overview.png)

![Daily Stress Episode Trajectories](artifacts/crisis_episodes.png)

## Signals and risk control

- **Signals:** Blend EMA crossovers (`16/64`, `32/128`, `64/256`; weights `0.25/0.35/0.20`) with 126-day log momentum (`0.20`). Normalize by 63-day EWMA volatility and clip the signal to `[-2.5, 2.5]`.
- **Risk:** Target 15% annualized volatility at instrument and portfolio levels. Portfolio scaling uses lagged 63-day volatility; per-asset positions and total gross leverage are capped at `3x` NAV.
- **Accounting:** Positions lag signals by one day. NAV uses simple returns; rebalancing fees are solved against weights that drift with prices. A 5 bps fee applies to traded notional.

## Running the study

```bash
git clone https://github.com/Juliansaiani/systematic-macro-cta.git
cd systematic-macro-cta
python -m pip install -r requirements.txt
python -m pip install -e '.[dev]'
python -m pytest -q
python -m macro_cta.pipeline --verify
# Optional: fetch fresh Yahoo Finance closes into git-ignored data/cache/
python -m macro_cta.pipeline --refresh
```

By default, `--verify` reads the tracked adjusted-price snapshot in `data/snapshot/` so retroactive Yahoo Finance split/dividend updates do not break deterministic regression assertions. Interactive diagnostics are in [notebooks/research.ipynb](notebooks/research.ipynb).

## Assumptions

- ETF proxies simplify data handling but differ from futures. Financing, borrow fees, and ETF tracking drag are omitted.
- Signal horizons are fixed rather than searched over this sample. Monthly signal updates retain daily portfolio risk scaling.
- Execution uses closing marks and a flat turnover fee; intraday slippage and cross-market timing differences are omitted.
- The stress episodes are selected illustrations. Short reversals such as Q4 2018 can still lose money.

## What I implemented

The blended trend signal, instrument and portfolio volatility controls, daily and monthly position schedules, and transaction-cost accounting against weights that drift with prices.

## Reference

Moskowitz, Ooi & Pedersen (2012), [Time series momentum](https://doi.org/10.1016/j.jfineco.2011.11.003). This study uses ETF proxies and blended EMA/momentum signals rather than reproducing the paper's futures portfolio.

## License

MIT License — Research conducted in 2025; packaged and published in 2026. Copyright (c) 2025 Julian Saiani.
