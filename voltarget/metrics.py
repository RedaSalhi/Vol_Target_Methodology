"""Performance and risk statistics."""
import numpy as np
import pandas as pd

from . import config as C


def max_drawdown(r: pd.Series) -> float:
    nav = (1 + r).cumprod()
    return float((nav / nav.cummax() - 1).min())


def drawdown_series(r: pd.Series) -> pd.Series:
    nav = (1 + r).cumprod()
    return nav / nav.cummax() - 1


def summary(results: dict, rf_daily: pd.Series, benchmark: str = C.BENCHMARK_NAME) -> pd.DataFrame:
    A = C.TRADING_DAYS
    bench = results[benchmark].returns
    rows = {}
    for name, res in results.items():
        r = res.returns
        rf = rf_daily.reindex(r.index).fillna(0.0)
        ex = r - rf
        years = len(r) / A
        cagr = (1 + r).prod() ** (1 / years) - 1
        vol = r.std() * np.sqrt(A)
        downside = ex[ex < 0].std() * np.sqrt(A)
        mdd = max_drawdown(r)
        active = (r - bench).dropna()
        te = active.std() * np.sqrt(A)
        beta = np.cov(r, bench)[0, 1] / bench.var()
        rows[name] = {
            "CAGR": cagr,
            "Ann. volatility": vol,
            "Sharpe (excess of T-bill)": ex.mean() * A / vol if vol > 0 else np.nan,
            "Sortino": ex.mean() * A / downside if downside > 0 else np.nan,
            "Max drawdown": mdd,
            "Calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
            "Worst month": r.resample("ME").apply(lambda x: (1 + x).prod() - 1).min(),
            "Beta vs benchmark": beta,
            "Tracking error vs benchmark": te,
            "Information ratio": active.mean() * A / te if te > 0 else np.nan,
            "Avg exposure": res.exposure.mean(),
            "Ann. turnover (one-way)": res.turnover.sum() / years,
            "Ann. cost drag": res.costs.sum() / years,
            "Final value of $100": 100 * (1 + r).prod(),
        }
    return pd.DataFrame(rows).T


def episode_returns(results: dict, episodes: dict = C.EPISODES) -> pd.DataFrame:
    out = {}
    for ep, (a, b) in episodes.items():
        out[ep] = {n: (1 + res.returns.loc[a:b]).prod() - 1 for n, res in results.items()}
    return pd.DataFrame(out)


def calendar_returns(results: dict) -> pd.DataFrame:
    return pd.DataFrame({n: res.returns.groupby(res.returns.index.year)
                         .apply(lambda x: (1 + x).prod() - 1)
                         for n, res in results.items()})
