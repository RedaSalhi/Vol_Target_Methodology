# US Tech Volatility Targeting — Portfolio Management Part 4

Question: *can we keep portfolio volatility roughly constant while capturing the
long-term upside of US technology stocks?*

```bash
pip install -r requirements.txt
python run_backtest.py            # cached data (data/prices.csv)
python run_backtest.py --refresh  # re-download from Yahoo Finance
```

Outputs: `output/results.xlsx` (all tables) and `output/figures/*.png` (charts for the deck).
All parameters are in `voltarget/config.py`.

## Design

| Parameter     | Choice                                                                                      |
| ------------- | ------------------------------------------------------------------------------------------- |
| Universe      | 20 largest US tech / internet-platform stocks **as of 31-Dec-2015**, equally weighted |
| Benchmark     | Nasdaq-100 (QQQ, total return)                                                              |
| Backtest      | 4-Jan-2016 → today, daily data, 2013–2015 used as warm-up                                 |
| Rebalancing   | Weekly (Friday close)                                                                       |
| Risk estimate | 20-day realised vol of the basket (60d and EWMA as robustness checks)                       |
| Exposure      | `L_t = min(1, σ_target / σ̂_t)`, remainder in 3-month T-bills (^IRX)                   |
| Constraints   | Long-only, no leverage (L ≤ 100%), 10 bp one-way costs                                     |

Strategies: S1 Buy & Hold (reference), S2 Vol Target 15% (the mandate), S3 Conditional (fully
invested unless σ̂ exceeds the 80th percentile of its own past, then scaled down to that level).

Sector comparison: the same five strategies run on 14 US health care equipment stocks
(largest at end-2015 that are still listed; benchmark IHI). Volatility targeting meets
the 15% target there too but lowers the Sharpe ratio (0.50 vs 0.58 for buy and hold).

### Top-5 momentum variant (run alongside the 20-stock basket)

At **every weekly rebalance** the full 20-stock universe is re-ranked on past
momentum (`P_t / P_{t-126} - 1`, ~6 months, data up to the close of t only) and the
**5 best names** are held; the others are sold. Index rules for the weights:
(1) `w_i = m_i / Σ m_j` over the 5 names, (2) 40% cap per stock with the excess
redistributed pro rata, (3) equal weights in any week where one of the 5 has `m_i ≤ 0`. The same S1–S3
exposure rules are applied, with σ̂ measured on the weighted basket just selected (the basket
about to be held). Results carry the suffix `| Top-5`; charts are `*_top5.png` plus
`06_top5_vs_20_stocks.png`; Excel has the holdings at each rebalance. Parameters:
`N_SELECT`, `MOMENTUM_WINDOW`, `MOMENTUM_SKIP`, `TOP_WEIGHTING`, `MAX_WEIGHT` in `config.py`.
Robustness covers equal weights, no cap, 3-month and 12-1 momentum, Top-3 and Top-10.

**No look-ahead:** σ̂ uses data up to the close of day t, trades happen at that
close, and the new weights earn returns from t+1. Weights drift between rebalances,
so turnover and costs are measured against the drifted portfolio.

## Known limitations (put them on a slide — examiners appreciate it)

* The universe was picked from memory of the end-2015 market caps; check it against a
  real Dec-2015 constituent list. Even so, including names like NVDA and AVGO is
  correct for 2015 but they drive much of S1's out-performance vs QQQ.
* With the 100% leverage cap, the strategy can only de-risk; Moreira & Muir (2017)
  allow leverage when volatility is low.
* Vol is estimated on a constantly equal-weighted basket, a close proxy for the
  weekly-rebalanced portfolio actually held.
