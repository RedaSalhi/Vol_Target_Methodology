"""Backtest of the Equilibre US Tech Risk Control 5.5% Index.

    python run_backtest.py            # uses cached data in data/
    python run_backtest.py --refresh  # re-download from Yahoo Finance

Outputs (in ./output):
    results.xlsx    every table (summary, levels, weights, diagnostics, robustness,
                    attribution, drawdowns, note illustration)
    figures/*.png   charts used by the presentation, report, factsheet and handbook
"""
import argparse

import numpy as np
import pandas as pd

from voltarget import backtest as B, config as C, metrics as M, plots as P, product as PR
from voltarget.data import load_adv, load_prices

PCT = ["CAGR", "Ann. volatility", "Max drawdown", "Worst month", "Best month",
       "Positive months", "Tracking error vs Nasdaq-100", "Avg equity exposure",
       "Ann. turnover", "Ann. cost drag"]
ROBUST_COLS = ["CAGR", "Ann. volatility", "Sharpe (excess of T-bill)", "Max drawdown",
               "Avg equity exposure", "Ann. turnover"]


def pretty(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy().astype(object)
    for c in df.columns:
        if c in PCT:
            out[c] = df[c].map(lambda v: f"{v:.1%}")
        elif c == "Final value of $100":
            out[c] = df[c].map(lambda v: f"${v:,.0f}")
        else:
            out[c] = df[c].map(lambda v: f"{v:.2f}")
    return out


def robustness(stocks, bench, rf) -> pd.DataFrame:
    """The index under alternative estimation and trading choices."""
    cases = {
        "Base case": {},
        "Covariance on 20 days": dict(cov_window=20),
        "Covariance on 120 days": dict(cov_window=120),
        "Covariance on 250 days": dict(cov_window=250),
        "Ex-ante vol on 20 days only": dict(vol_windows=(20,)),
        "Ex-ante vol on 60 days only": dict(vol_windows=(60,)),
        "Daily rebalancing": dict(freq=None),
        "Monthly rebalancing": dict(freq="M"),
        "Inverse-vol weights (no correlation)": dict(method="inverse_vol"),
        "Equal sector weights": dict(method="equal"),
        "No transaction costs": dict(tc_bps=0),
        "Costs of 25 bp": dict(tc_bps=25),
    }
    rows = {}
    for label, kw in cases.items():
        res, _, _ = B.run_all(stocks, bench, rf, comparisons=False, **kw)
        rows[label] = M.summary({**res, C.BENCHMARK_NAME: B.buy_and_hold(C.BENCHMARK_NAME, bench)},
                                rf).loc[C.INDEX_SHORT, ROBUST_COLS]
    return pd.DataFrame(rows).T


def subperiods(results, rf) -> pd.DataFrame:
    periods = {"2016-2019": ("2016", "2019"), "2020-2022": ("2020", "2022"),
               "2023-today": ("2023", None)}
    out = {}
    for lab, (a, b) in periods.items():
        sub = {n: B.Result(n, r.returns.loc[a:b], r.gross_returns.loc[a:b],
                           r.exposure.loc[a:b], r.turnover.loc[a:b], r.costs.loc[a:b])
               for n, r in results.items()}
        s = M.summary(sub, rf)
        for n in s.index:
            out[(lab, n)] = s.loc[n, ["CAGR", "Ann. volatility", "Sharpe (excess of T-bill)",
                                      "Max drawdown"]]
    return pd.DataFrame(out).T


def liquidity(idx_res, adv: pd.Series, aum: float = 500e6, part: float = 0.05):
    """Largest weight of each stock in the index and the fund size it allows."""
    rows = {}
    for sector, tickers in C.SECTORS.items():
        w = idx_res.weights[sector]
        for t in tickers:
            wmax = w.max() / len(tickers)
            wavg = w.mean() / len(tickers)
            rows[t] = {"Company": C.NAMES[t], "Sector": sector,
                       "ADV (USD m)": adv[t] / 1e6,
                       "Average weight": wavg, "Maximum weight": wmax,
                       "Share of ADV at max weight, $500m": aum * wmax / adv[t],
                       "Capacity (USD bn)": part * adv[t] / wmax / 1e9}
    return pd.DataFrame(rows).T.sort_values("Capacity (USD bn)")


def main(refresh: bool = False):
    stocks, bench, rf = load_prices(refresh)
    print(f"Data: {stocks.index[0].date()} -> {stocks.index[-1].date()}, "
          f"{stocks.shape[1]} stocks")

    results, diag, sec_r = B.run_all(stocks, bench, rf)
    idx = results[C.INDEX_SHORT]
    stats = M.summary(results, rf)
    sectors = M.summary({**{s: B.Result(s, sec_r[s].loc[C.BACKTEST_START:],
                                        sec_r[s].loc[C.BACKTEST_START:],
                                        pd.Series(1.0, index=sec_r.loc[C.BACKTEST_START:].index),
                                        sec_r[s].loc[C.BACKTEST_START:] * 0,
                                        sec_r[s].loc[C.BACKTEST_START:] * 0)
                            for s in C.SECTORS},
                         C.BENCHMARK_NAME: results[C.BENCHMARK_NAME]}, rf)
    volctl = pd.DataFrame({n: M.vol_control(r.returns) for n, r in results.items()})
    episodes = M.episode_returns(results)
    calendar = M.calendar_returns(results)
    monthly = M.monthly_table(idx.returns)
    attrib = M.attribution(idx, sec_r, rf)
    dds = M.drawdown_table(idx.returns)
    dds_q = M.drawdown_table(results[C.BENCHMARK_NAME].returns)
    robust = robustness(stocks, bench, rf)
    subs = subperiods(results, rf)
    try:
        adv = load_adv(refresh)
        liq = liquidity(idx, adv)
    except Exception as e:                       # offline and no cache
        print("ADV unavailable:", e)
        liq = pd.DataFrame()

    # Capital-protected twin-win note (Monte Carlo pricing, monthly-issue backtest)
    rate = C.NOTE_RATE or PR.latest_rate(rf)
    er = PR.excess_return(idx.returns, rf)
    er_q = PR.excess_return(results[C.BENCHMARK_NAME].returns, rf)
    terms = pd.DataFrame({
        C.INDEX_SHORT: PR.twin_win_terms(C.INDEX_PRICING_VOL, rate),
        C.BENCHMARK_NAME: PR.twin_win_terms(C.NASDAQ_PRICING_VOL, rate)}).T
    notes = PR.historical_notes(er, terms.loc[C.INDEX_SHORT, "Participation"])
    notes_q = PR.historical_notes(er_q, terms.loc[C.BENCHMARK_NAME, "Participation"])
    notes_sum = pd.DataFrame({C.INDEX_SHORT: PR.notes_summary(notes),
                              C.BENCHMARK_NAME: PR.notes_summary(notes_q)})
    sens = PR.sensitivity(rate)
    grid = PR.barrier_grid({C.INDEX_SHORT: (er, C.INDEX_PRICING_VOL),
                            C.BENCHMARK_NAME: (er_q, C.NASDAQ_PRICING_VOL)}, rate)

    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(f"\n=== Summary (from {C.BACKTEST_START}) ===")
    print(pretty(stats).T.to_string())
    print("\n=== Sector sub-indices ===")
    print(pretty(sectors).T.to_string())
    print("\n=== Volatility control ===")
    print(volctl.map(lambda v: f"{v:.1%}").to_string())
    print("\n=== Episodes ===")
    print(episodes.T.map(lambda v: f"{v:.1%}").to_string())
    print("\n=== Calendar years ===")
    print(calendar.map(lambda v: f"{v:.1%}").to_string())
    print("\n=== Attribution (index) ===")
    print(attrib.map(lambda v: f"{v:.2%}").to_string())
    print("\n=== Deepest drawdowns, index ===")
    print(dds.to_string())
    print("\n=== Deepest drawdowns, Nasdaq-100 ===")
    print(dds_q.to_string())
    print("\n=== Robustness ===")
    print(robust.to_string(float_format=lambda v: f"{v:.3f}"))
    print("\n=== Sub-periods ===")
    print(subs.to_string(float_format=lambda v: f"{v:.3f}"))
    if not liq.empty:
        print("\n=== Liquidity ===")
        print(liq.to_string())
    d = diag.loc[C.BACKTEST_START:]
    print("\n=== Diagnostics (averages over the backtest) ===")
    print(d.mean().to_string(float_format=lambda v: f"{v:.3f}"))
    print("min exposure", d.exposure.min(), d.exposure.idxmin().date(),
          "max", d.exposure.max(), d.exposure.idxmax().date())
    print(f"\n=== Twin-win terms (rate {rate:.2%}, {C.NOTE_MATURITY}y, barriers "
          f"+{C.NOTE_UP_BARRIER - 1:.0%} / -{1 - C.NOTE_DOWN_BARRIER:.0%}, {C.MC_PATHS:,} MC paths) ===")
    print(terms.T.to_string(float_format=lambda v: f"{v:.4f}"))
    print("\nParticipation sensitivity (pricing vol x rate)\n",
          sens.to_string(float_format=lambda v: f"{v:.0%}"))
    print("\nNotes issued every month\n", notes_sum.to_string(float_format=lambda v: f"{v:.3f}"))
    print("\nBarrier grid\n", grid.to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"Realised vol ER index {PR.realised_vol(er):.2%}")

    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(C.OUTPUT_DIR / "results.xlsx") as xw:
        stats.to_excel(xw, sheet_name="Summary")
        sectors.to_excel(xw, sheet_name="Sector sub-indices")
        volctl.to_excel(xw, sheet_name="Volatility control")
        episodes.T.to_excel(xw, sheet_name="Episodes")
        calendar.to_excel(xw, sheet_name="Calendar years")
        monthly.to_excel(xw, sheet_name="Monthly returns")
        attrib.to_excel(xw, sheet_name="Attribution")
        dds.to_excel(xw, sheet_name="Drawdowns index", index=False)
        robust.to_excel(xw, sheet_name="Robustness")
        subs.to_excel(xw, sheet_name="Sub-periods")
        if not liq.empty:
            liq.to_excel(xw, sheet_name="Liquidity")
        diag.loc[C.BACKTEST_START:].to_excel(xw, sheet_name="Rebalancing diagnostics")
        pd.DataFrame({n: r.level for n, r in results.items()}).to_excel(xw, sheet_name="Levels")
        idx.weights.to_excel(xw, sheet_name="Index weights")
        terms.T.to_excel(xw, sheet_name="Note terms")
        sens.to_excel(xw, sheet_name="Note sensitivity")
        notes_sum.to_excel(xw, sheet_name="Notes summary")
        notes.to_excel(xw, sheet_name="Notes on index")
        notes_q.to_excel(xw, sheet_name="Notes on Nasdaq-100")
        grid.to_excel(xw, sheet_name="Twin-win barrier grid", index=False)

    P.make_all(results, diag, sec_r, rf, notes, notes_q, terms, stats=stats, sectors=sectors,
               cal=calendar, ep=episodes, attrib=attrib, rate=rate)
    print(f"\nSaved tables to {C.OUTPUT_DIR / 'results.xlsx'} and charts to {C.FIG_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download prices")
    main(ap.parse_args().refresh)
