"""Performance, risk and attribution statistics."""
import numpy as np
import pandas as pd

from . import config as C

A = C.TRADING_DAYS


def max_drawdown(r: pd.Series) -> float:
    nav = (1 + r).cumprod()
    return float((nav / nav.cummax() - 1).min())


def drawdown_series(r: pd.Series) -> pd.Series:
    nav = (1 + r).cumprod()
    return nav / nav.cummax() - 1


def rolling_vol(r: pd.Series, window: int = 63) -> pd.Series:
    """Realised volatility over the last `window` days, annualised."""
    return r.rolling(window).std() * np.sqrt(A)


def monthly_returns(r: pd.Series) -> pd.Series:
    return r.resample("ME").apply(lambda x: (1 + x).prod() - 1)


def summary(results: dict, rf_daily: pd.Series, benchmark: str = C.BENCHMARK_NAME
            ) -> pd.DataFrame:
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
        m = monthly_returns(r)
        rows[name] = {
            "CAGR": cagr,
            "Ann. volatility": vol,
            "Sharpe (excess of T-bill)": ex.mean() * A / vol if vol > 0 else np.nan,
            "Sortino": ex.mean() * A / downside if downside > 0 else np.nan,
            "Max drawdown": mdd,
            "Calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
            "Worst month": m.min(),
            "Best month": m.max(),
            "Positive months": (m > 0).mean(),
            "Beta vs Nasdaq-100": beta,
            "Tracking error vs Nasdaq-100": te,
            "Avg equity exposure": res.exposure.mean(),
            "Ann. turnover": res.turnover.sum() / years,
            "Ann. cost drag": res.costs.sum() / years,
            "Final value of $100": 100 * (1 + r).prod(),
        }
    return pd.DataFrame(rows).T


def vol_control(r: pd.Series, target: float = C.VOL_TARGET) -> pd.Series:
    """How well the realised volatility stays near the ceiling."""
    v63 = rolling_vol(r, 63).dropna()
    yearly = r.groupby(r.index.year).std() * np.sqrt(A)
    return pd.Series({
        "Realised vol, full period": r.std() * np.sqrt(A),
        "Median 3-month realised vol": v63.median(),
        "Share of 3-month windows above 6.5%": (v63 > target + 0.01).mean(),
        "Share of 3-month windows between 4.5% and 6.5%":
            ((v63 >= target - 0.01) & (v63 <= target + 0.01)).mean(),
        "Highest 3-month realised vol": v63.max(),
        "Lowest calendar-year vol": yearly.min(),
        "Highest calendar-year vol": yearly.max(),
    })


def episode_returns(results: dict, episodes: dict = C.EPISODES) -> pd.DataFrame:
    out = {}
    for ep, (a, b) in episodes.items():
        out[ep] = {n: (1 + res.returns.loc[a:b]).prod() - 1 for n, res in results.items()}
    return pd.DataFrame(out)


def calendar_returns(results: dict) -> pd.DataFrame:
    return pd.DataFrame({n: res.returns.groupby(res.returns.index.year)
                         .apply(lambda x: (1 + x).prod() - 1)
                         for n, res in results.items()})


def monthly_table(r: pd.Series) -> pd.DataFrame:
    """Year x month grid of monthly returns, plus the full-year return."""
    m = monthly_returns(r)
    tab = m.groupby([m.index.year, m.index.month]).first().unstack()
    tab.columns = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep",
                   "Oct", "Nov", "Dec"][:tab.shape[1]]
    tab["Year"] = r.groupby(r.index.year).apply(lambda x: (1 + x).prod() - 1)
    return tab


def attribution(res, asset_returns: pd.DataFrame, rf_daily: pd.Series) -> pd.DataFrame:
    """Return contribution of each sector and of T-bills, per calendar year
    (sum of daily weight x return; compounding residual shown separately)."""
    R = asset_returns.reindex(res.weights.index).fillna(0.0)
    contrib = res.weights * R[res.weights.columns]
    cash = (1 - res.weights.sum(axis=1)) * rf_daily.reindex(res.weights.index).fillna(0.0)
    contrib["T-bills"] = cash
    contrib["Costs"] = -res.costs
    yearly = contrib.groupby(contrib.index.year).sum()
    total = res.returns.groupby(res.returns.index.year).apply(lambda x: (1 + x).prod() - 1)
    yearly["Compounding"] = total - yearly.sum(axis=1)
    yearly["Total"] = total
    full = contrib.sum() / (len(contrib) / A)
    yearly.loc["Average per year"] = list(full) + [np.nan, np.nan]
    return yearly


def drawdown_table(r: pd.Series, n: int = 5) -> pd.DataFrame:
    """The n deepest peak-to-trough drawdowns with their dates and recovery."""
    nav = (1 + r).cumprod()
    dd = nav / nav.cummax() - 1
    rows, used = [], pd.Series(False, index=dd.index)
    for _ in range(n):
        cand = dd[~used]
        if cand.empty or cand.min() >= 0:
            break
        trough = cand.idxmin()
        peak = nav.loc[:trough].idxmax()
        after = dd.loc[trough:]
        rec = after[after >= 0].index
        end = rec[0] if len(rec) else None
        rows.append({"Peak": peak.date(), "Trough": trough.date(),
                     "Recovery": end.date() if end is not None else "not yet",
                     "Depth": dd.loc[trough],
                     "Days to trough": (trough - peak).days,
                     "Days to recover": (end - trough).days if end is not None else np.nan})
        used.loc[peak:(end if end is not None else dd.index[-1])] = True
    return pd.DataFrame(rows)
