# Equilibre US Tech Risk Control 5.5% Index — Portfolio Management Part 4

A rules-based index on 20 US tech stocks that keeps its volatility near a **5.5% ceiling**.
It is designed as the underlying of capital-protected barrier notes (twin win).

```bash
pip install -r requirements.txt
python run_backtest.py            # cached data (data/prices.csv, data/adv.csv)
python run_backtest.py --refresh  # re-download from Yahoo Finance
```

Outputs: `output/results.xlsx` (every table) and `output/figures/*.png` (every chart).
All parameters are in `voltarget/config.py`.

## Index rules (weekly, Friday close, no look-ahead)

1. **Underlyings.** There are four equal-weight sector sub-indices, reset each quarter, plus 3-month T-bills (`^IRX`). The sectors are built from the 20 largest US tech stocks on 31-Dec-2015:
   - Semiconductors (7 stocks)
   - Software (4)
   - Internet (5)
   - Hardware & IT services (4)
2. **Risk model.** The 60-day covariance matrix of the four sectors, which holds their volatilities and correlations.
3. **Equal risk contribution.** Relative weights `x` such that each sector supplies 25% of the risk: `x_j (Σx)_j = ¼ x'Σx`. Solved by cyclical coordinate descent.
4. **Volatility estimate.** `σ̂ = max(σ20d, σ60d)` of the mix `x`.
5. **Exposure.** `k = min(100%, 5.5% / σ̂)`. Sector weights are `k·x` and the remaining `1 − k` goes to T-bills. There is no leverage.
6. **Costs.** 10 bp per unit of turnover, measured against drifted weights. Sub-index reset turnover is also charged.

When equity volatility spikes, the index cuts exposure and moves into T-bills.

## Results (4-Jan-2016 → 27-Nov-2026, net of costs)

| | Index | Static mix (same vol) | Nasdaq-100 |
|---|---|---|---|
| Return a year | 7.5% | 7.5% | 18.4% |
| Volatility | 5.6% | 5.6% | 22.5% |
| Sharpe | 0.92 | 0.93 | 0.76 |
| Max drawdown | −8.5% | −9.7% | −35.1% |
| 3-month vol within 4.5–6.5% | 67% | 31% | 0% |

These results come from a backtest on past data, not from live trading.

**Use case.** A 2-year capital-protected twin win: 100 zero-coupon + P × [ATM call up-and-out at +20% + ATM put down-and-out at −7%], barriers on daily closes, 4.15% rate, 1% fees a year.
- Monte Carlo pricing: driftless GBM on the excess-return index, daily steps, 200,000 antithetic paths, fixed seed; a vanilla call on the same paths matches Black–Scholes.
- On the index (priced at 7% vol) the participation is **210%**. Issued monthly 2016–2024, **85%** of notes paid more than the capital (7.4% a year on average).
- On the Nasdaq-100 (priced at 22% vol) the headline participation is 1,399%, but only **5%** of notes paid more than the capital (1.5% a year on average): the corridor breaks too often.

The pricing, the barrier grid and the note backtest are in `voltarget/product.py`.

## Documents

| Folder | Content |
|---|---|
| `presentation/` | 10-minute pitch, 18 slides plus a 9-slide appendix (incl. image credits) |
| `handbook/` | Index Handbook, 63 pages: rulebook, backtest, risks, product use case, glossary |
| `factsheet/` | 2-page marketing factsheet |
| `report/` | 3-page written report |
| `notes/` | Team notes in French: methodology, definitions, pitch split, jury Q&A |
| `assets/` | Shared visual identity: Equilibre logo and photo/logo macros (`equilibre_brand.tex`), photos, constituent logos; sources and licences in `assets/CREDITS.md` |

Compile each one with `latexmk -xelatex` in its folder. XeLaTeX is needed for the Avenir Next and Georgia system fonts.

## Code

| File | Role |
|---|---|
| `voltarget/backtest.py` | Sub-indices, ERC solver, volatility rule, index engine, comparison strategies |
| `voltarget/metrics.py` | Performance, volatility control, drawdowns, attribution |
| `voltarget/product.py` | Twin-win Monte Carlo pricing, barrier grid and simulated note history |
| `voltarget/plots.py` | Charts |
| `voltarget/data.py` | Yahoo Finance download and cache |

## Known limitations

- **One period.** The backtest covers a single, very strong decade for US tech. The stable 5.5% volatility is the robust result; the 0.92 Sharpe ratio is not.
- **Fixed constituents.** The list is frozen with information from end-2015. A live index needs an annual review.
- **Sudden shocks.** A crash that starts from a calm market can push volatility above the ceiling for a few weeks. The worst 3-month volatility was 9.1%.
- **Simplified pricing.** The twin win is priced by Monte Carlo on a driftless lognormal model at a flat rate, without skew or gap risk. The index's real drift made the +20% barrier hit more often than priced (15% vs 6%). It is an indication, not a dealer quote.
