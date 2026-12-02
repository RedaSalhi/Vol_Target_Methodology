"""Run the full US Tech Volatility-Targeting study.

    python run_backtest.py            # uses cached data in data/prices.csv
    python run_backtest.py --refresh  # re-download from Yahoo Finance

Two universes are run side by side:
    * 20 stocks  - the full equal-weighted basket (original methodology)
    * Top-5      - at every weekly rebalance, the 5 names with the best past
                   momentum (6 months by default) are re-selected from the full
                   20-stock basket and weighted in proportion to their momentum
                   (40% cap per name, equal weights if any momentum is <= 0).

A third run applies the same five strategies to US health care equipment stocks
(benchmark: IHI) to compare the two sectors.

Outputs (in ./output):
    results.xlsx    - every table (summary, episodes, calendar years, robustness,
                      Top-5 holdings at each rebalance)
    figures/*.png   - charts for the pitch deck (*_top5.png for the Top-5 variant)
"""
import argparse

import pandas as pd

from voltarget import backtest as B, config as C, metrics as M, plots as P  # noqa
from voltarget.data import load_health_prices, load_prices

FMT_PCT = ["CAGR", "Ann. volatility", "Max drawdown", "Worst month", "Tracking error vs benchmark",
           "Avg exposure", "Ann. turnover (one-way)", "Ann. cost drag"]


def pretty(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy().astype(object)
    for c in df.columns:
        if c in FMT_PCT:
            out[c] = df[c].map(lambda v: f"{v:.1%}")
        elif c == "Final value of $100":
            out[c] = df[c].map(lambda v: f"${v:,.0f}")
        else:
            out[c] = df[c].map(lambda v: f"{v:.2f}")
    return out


TOP5 = dict(n_select=C.N_SELECT, suffix=C.TOP_SUFFIX)
ROBUST_COLS = ["CAGR", "Ann. volatility", "Sharpe (excess of T-bill)",
               "Max drawdown", "Ann. turnover (one-way)"]


HEALTH = dict(bench_name=C.HEALTH_BENCHMARK_NAME)


def robustness(stocks, bench, rf, universe: dict | None = None) -> pd.DataFrame:
    """S2 (15% target) and S3 (conditional) under alternative estimators and cost levels.
    `universe` = extra run_all kwargs (e.g. TOP5)."""
    universe = universe or {}
    cases = {
        "20d rolling, 10bp (base)": dict(vol_window=20),
        "60d rolling, 10bp": dict(vol_window=60),
        "EWMA lambda=0.94, 10bp": dict(estimator="ewma"),
        "20d rolling, 0bp": dict(vol_window=20, tc_bps=0),
        "20d rolling, 25bp": dict(vol_window=20, tc_bps=25),
    }
    if universe.get("n_select"):
        cases["3-month momentum"] = dict(mom_window=63)
        cases["12-1 month momentum"] = dict(mom_window=231, mom_skip=21)
        cases["Equal weights (no momentum weighting)"] = dict(weighting="equal")
        cases["Momentum weights, no 40% cap"] = dict(cap=None)
        cases["Top-3 instead of Top-5"] = dict(n_select=3)
        cases["Top-10 instead of Top-5"] = dict(n_select=10)
    rows = {}
    sfx = universe.get("suffix", "")
    for label, kw in cases.items():
        res, _ = B.run_all(stocks, bench, rf, **{**universe, **kw})
        s = M.summary(res, rf, universe.get("bench_name", C.BENCHMARK_NAME))
        for n in ["S2 Vol Target 15%", "S3 Conditional VT"]:
            rows[(label, n)] = s.loc[n + sfx, ROBUST_COLS]
    return pd.DataFrame(rows).T


def top5_weights(stocks) -> pd.DataFrame:
    """Target Top-5 weights on each rebalance date of the backtest."""
    w = B.top_n_weights(stocks)
    idx = w.index[w.index >= pd.Timestamp(C.BACKTEST_START)]
    return w.loc[B.rebalance_dates(idx)]


def holdings_table(stocks) -> pd.DataFrame:
    """Names, momentum and target weight in the Top-5 basket at each rebalance."""
    W = top5_weights(stocks)
    mom = B.momentum(stocks, C.MOMENTUM_WINDOW, C.MOMENTUM_SKIP)
    rows = {}
    for d, w in W.iterrows():
        names = mom.loc[d][w > 0].sort_values(ascending=False)
        rows[d.date()] = {f"#{i+1}": f"{t} {w[t]:.0%} (mom {m:+.0%})"
                          for i, (t, m) in enumerate(names.items())}
    return pd.DataFrame(rows).T


def weight_stats(stocks) -> pd.Series:
    """How concentrated the momentum-weighted Top-5 basket is."""
    W = top5_weights(stocks)
    mx = W.max(axis=1)
    equal = (W[W > 0].std(axis=1) < 1e-9)
    return pd.Series({
        "Average largest weight": mx.mean(),
        "Average smallest weight": W[W > 0].min(axis=1).mean(),
        "Share of weeks at the 40% cap": (mx >= C.MAX_WEIGHT - 1e-9).mean() if C.MAX_WEIGHT else 0.0,
        "Share of weeks in equal-weight fallback": equal.mean(),
    })


def selection_frequency(stocks) -> pd.Series:
    """Share of weekly rebalances in which each stock is part of the Top-5."""
    sel = B.top_n_selection(stocks, C.N_SELECT, C.MOMENTUM_WINDOW, C.MOMENTUM_SKIP)
    idx = sel.index[sel.index >= pd.Timestamp(C.BACKTEST_START)]
    return sel.loc[B.rebalance_dates(idx)].mean().sort_values(ascending=False)


def main(refresh: bool = False):
    stocks, bench, rf = load_prices(refresh)
    print(f"Data: {stocks.index[0].date()} -> {stocks.index[-1].date()}, "
          f"{stocks.shape[1]} stocks")

    results, sigma = B.run_all(stocks, bench, rf)
    res5, sigma5 = B.run_all(stocks, bench, rf, **TOP5)
    stats = M.summary(results, rf)
    stats5 = M.summary(res5, rf)
    allres = {**results, **{n: r for n, r in res5.items() if "QQQ" not in n}}
    stats_all = M.summary(allres, rf)
    episodes = M.episode_returns(allres)
    calendar = M.calendar_returns(allres)
    robust = robustness(stocks, bench, rf)
    robust5 = robustness(stocks, bench, rf, TOP5)
    hstocks, hbench, hrf = load_health_prices(refresh)
    resH, sigmaH = B.run_all(hstocks, hbench, hrf, **HEALTH)
    statsH = M.summary(resH, hrf, C.HEALTH_BENCHMARK_NAME)
    episodesH = M.episode_returns(resH)
    calendarH = M.calendar_returns(resH)
    robustH = robustness(hstocks, hbench, hrf, HEALTH)
    holdings = holdings_table(stocks)
    freq = selection_frequency(stocks)
    wstats = weight_stats(stocks)

    pd.set_option("display.width", 250, "display.max_columns", 20)
    print("\n=== Summary, 20 stocks (backtest from", C.BACKTEST_START, ") ===")
    print(pretty(stats).T.to_string())
    print(f"\n=== Summary, Top-{C.N_SELECT} momentum ({C.MOMENTUM_WINDOW}d) "
          "re-selected from the 20 at each rebalance ===")
    print(pretty(stats5).T.to_string())
    print("\n=== Returns during market episodes ===")
    print(episodes.T.map(lambda v: f"{v:.1%}").to_string())
    print("\n=== Robustness, 20 stocks ===")
    print(robust.to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"\n=== Robustness, Top-{C.N_SELECT} ===")
    print(robust5.to_string(float_format=lambda v: f"{v:.3f}"))
    print("\n=== Summary, US health care equipment ===")
    print(pretty(statsH).T.to_string())
    print("\n=== Health care equipment, returns during market episodes ===")
    print(episodesH.T.map(lambda v: f"{v:.1%}").to_string())
    print("\n=== Robustness, health care equipment ===")
    print(robustH.to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"\n=== Share of weekly rebalances in the Top-{C.N_SELECT} ===")
    print(freq.map(lambda v: f"{v:.0%}").to_string())
    print("\n=== Top-5 weights ===")
    print(wstats.map(lambda v: f"{v:.1%}").to_string())

    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(C.OUTPUT_DIR / "results.xlsx") as xw:
        stats_all.to_excel(xw, sheet_name="Summary")
        stats.to_excel(xw, sheet_name="Summary 20 stocks")
        stats5.to_excel(xw, sheet_name="Summary Top-5")
        episodes.T.to_excel(xw, sheet_name="Episodes")
        calendar.to_excel(xw, sheet_name="Calendar years")
        robust.to_excel(xw, sheet_name="Robustness 20 stocks")
        robust5.to_excel(xw, sheet_name="Robustness Top-5")
        statsH.to_excel(xw, sheet_name="Summary Health")
        episodesH.T.to_excel(xw, sheet_name="Episodes Health")
        calendarH.to_excel(xw, sheet_name="Calendar years Health")
        robustH.to_excel(xw, sheet_name="Robustness Health")
        pd.DataFrame({n: r.nav for n, r in resH.items()}).to_excel(xw, sheet_name="NAV Health")
        pd.DataFrame({n: r.exposure for n, r in resH.items()}).to_excel(xw, sheet_name="Exposure Health")
        holdings.to_excel(xw, sheet_name="Top-5 holdings")
        freq.rename("Share of rebalances").to_excel(xw, sheet_name="Top-5 frequency")
        wstats.rename("Value").to_excel(xw, sheet_name="Top-5 weights")
        pd.DataFrame({n: r.nav for n, r in allres.items()}).to_excel(xw, sheet_name="NAV")
        pd.DataFrame({n: r.exposure for n, r in allres.items()}).to_excel(xw, sheet_name="Exposure")
    P.make_all(results, sigma, stats)
    P.make_all(res5, sigma5, stats5, tag="_top5", label="Top-5 momentum - ")
    P.compare_universes(results, res5, stats, stats5)
    P.make_all(resH, sigmaH, statsH, tag="_health", label="Health care equipment - ")
    P.compare_sectors(results, resH, stats, statsH)
    P.exposure_sectors(results, resH)
    print(f"\nSaved tables to {C.OUTPUT_DIR / 'results.xlsx'} and charts to {C.FIG_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download prices")
    main(ap.parse_args().refresh)
