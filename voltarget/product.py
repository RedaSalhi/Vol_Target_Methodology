"""Capital-protected twin-win note on the index: the use case that gives the index its purpose.

The investor pays 100. At maturity the note repays 100 (a zero-coupon bond) plus
P x [call up-and-out + put down-and-out], both at-the-money on the excess-return
(ER) version of the underlying:

    call leg  max(S_T/S_0 - 1, 0), knocked out if the underlying ever closes at or above UP
    put leg   max(1 - S_T/S_0, 0), knocked out if the underlying ever closes at or below DOWN

So the investor earns P times the move, up or down, as long as the underlying stays
inside the corridor; a knocked-out leg pays nothing, and the capital is always repaid.
The participation P is what the option budget (100 - zero-coupon - fees) buys.

Pricing is Monte Carlo: a driftless geometric Brownian motion for the ER underlying
(forward = spot), daily close monitoring as in the backtest, antithetic variates, a
flat discount rate. A vanilla at-the-money call priced on the same paths is checked
against Black-Scholes. This is an illustration, not a dealer price: no skew,
vol-of-vol, gap risk or funding spread.
"""
from math import erf, exp, sqrt

import numpy as np
import pandas as pd

from . import config as C


def _ncdf(x: float) -> float:
    return 0.5 * (1 + erf(x / sqrt(2)))


def excess_return(r: pd.Series, rf_daily: pd.Series) -> pd.Series:
    """Daily return of the excess-return version: index return minus T-bill."""
    return r - rf_daily.reindex(r.index).fillna(0.0)


def atm_call_er(vol: float, T: float, rate: float) -> float:
    """Black-Scholes price (% of notional) of an at-the-money call on an ER index
    (no drift under the pricing measure: forward = spot)."""
    s = vol * sqrt(T)
    return exp(-rate * T) * (2 * _ncdf(s / 2) - 1)


def zero_coupon(T: float, rate: float) -> float:
    return exp(-rate * T)


def latest_rate(rf_daily: pd.Series) -> float:
    return float(rf_daily.dropna().iloc[-1] * C.TRADING_DAYS)


def realised_vol(r: pd.Series) -> float:
    return float(r.std() * np.sqrt(C.TRADING_DAYS))


# ---------------------------------------------------------------------------
# Monte Carlo
# ---------------------------------------------------------------------------
_PATHS: dict = {}


def simulate(vol: float, T: float = C.NOTE_MATURITY, n_paths: int = C.MC_PATHS,
             seed: int = C.MC_SEED, chunk: int = 10_000) -> dict:
    """Running maximum, running minimum and final value (start = 1) of n_paths
    driftless GBM paths with daily steps. Half the paths are antithetic."""
    key = (round(vol, 6), T, n_paths, seed)
    if key in _PATHS:
        return _PATHS[key]
    steps = int(round(T * C.TRADING_DAYS))
    dt = 1.0 / C.TRADING_DAYS
    rng = np.random.default_rng(seed)
    mx, mn, st = [], [], []
    half = chunk // 2
    for _ in range(int(np.ceil(n_paths / chunk))):
        z = rng.standard_normal((half, steps))
        z = np.vstack([z, -z])
        lp = np.cumsum(-0.5 * vol ** 2 * dt + vol * np.sqrt(dt) * z, axis=1)
        mx.append(np.exp(np.maximum(lp.max(axis=1), 0.0)))
        mn.append(np.exp(np.minimum(lp.min(axis=1), 0.0)))
        st.append(np.exp(lp[:, -1]))
    out = {"max": np.concatenate(mx)[:n_paths], "min": np.concatenate(mn)[:n_paths],
           "final": np.concatenate(st)[:n_paths]}
    _PATHS[key] = out
    return out


def _mean_se(x: np.ndarray) -> tuple[float, float]:
    """Mean and standard error; antithetic pairs are averaged first."""
    h = len(x) // 2
    pairs = 0.5 * (x[:h] + x[h:2 * h])
    return float(pairs.mean()), float(pairs.std(ddof=1) / np.sqrt(h))


def price_legs(vol: float, rate: float, T: float = C.NOTE_MATURITY,
               up: float = C.NOTE_UP_BARRIER, down: float = C.NOTE_DOWN_BARRIER) -> dict:
    """Monte Carlo prices (% of notional) of the two knock-out legs, their standard
    errors, the knock-out probabilities, and a vanilla-call check."""
    p = simulate(vol, T)
    disc = exp(-rate * T)
    cuo = np.where(p["max"] >= up, 0.0, np.maximum(p["final"] - 1, 0.0))
    pdo = np.where(p["min"] <= down, 0.0, np.maximum(1 - p["final"], 0.0))
    van = np.maximum(p["final"] - 1, 0.0)
    (c, c_se), (q, q_se), (v, v_se) = _mean_se(cuo), _mean_se(pdo), _mean_se(van)
    return {"Call up-and-out": disc * c, "Call up-and-out s.e.": disc * c_se,
            "Put down-and-out": disc * q, "Put down-and-out s.e.": disc * q_se,
            "P(up barrier hit)": float((p["max"] >= up).mean()),
            "P(down barrier hit)": float((p["min"] <= down).mean()),
            "Vanilla call, MC": disc * v, "Vanilla call, MC s.e.": disc * v_se,
            "Vanilla call, Black-Scholes": atm_call_er(vol, T, rate)}


def twin_win_terms(vol: float, rate: float, T: float = C.NOTE_MATURITY,
                   fees: float = C.NOTE_FEES, up: float = C.NOTE_UP_BARRIER,
                   down: float = C.NOTE_DOWN_BARRIER) -> dict:
    """Terms of the note per 100 invested: budget split and participation."""
    legs = price_legs(vol, rate, T, up, down)
    zc = zero_coupon(T, rate)
    budget = 1 - zc - fees * T
    cost = legs["Call up-and-out"] + legs["Put down-and-out"]
    part = budget / cost
    se = part * np.hypot(legs["Call up-and-out s.e."], legs["Put down-and-out s.e."]) / cost
    return {"Pricing vol": vol, "Zero-coupon": zc, "Fees": fees * T, "Option budget": budget,
            **legs, "Twin-win options (per 100% participation)": cost,
            "Participation": part, "Participation s.e.": se,
            "Best payoff, call side": 1 + part * (up - 1),
            "Best payoff, put side": 1 + part * (1 - down)}


def sensitivity(rate: float, vols=(0.055, 0.07, 0.09, 0.15, 0.22),
                rates=(0.02, 0.03, 0.04, 0.05)) -> pd.DataFrame:
    """Participation for several pricing vols (rows) and rates (columns)."""
    return pd.DataFrame({f"{r:.0%}": [twin_win_terms(v, r)["Participation"] for v in vols]
                         for r in rates}, index=[f"{v:.1%}" for v in vols])


# ---------------------------------------------------------------------------
# Backtest: one note issued on the first trading day of every month
# ---------------------------------------------------------------------------
def historical_notes(er: pd.Series, part: float, T: float = C.NOTE_MATURITY,
                     up: float = C.NOTE_UP_BARRIER, down: float = C.NOTE_DOWN_BARRIER
                     ) -> pd.DataFrame:
    """Notes issued monthly with today's terms, on the realised ER path,
    barriers observed on daily closes."""
    lvl = (1 + er).cumprod()
    starts = lvl.groupby(lvl.index.to_period("M")).head(1).index
    rows = {}
    for d in starts:
        end = d + pd.DateOffset(months=int(round(T * 12)))
        if end > lvl.index[-1]:
            break
        e = lvl.index[lvl.index.searchsorted(end)]
        # path from the issue-day close: the barrier is observed after issue
        path = lvl.loc[d:e] / lvl.loc[d]
        perf = path.iloc[-1] - 1
        ko_up, ko_dn = bool(path.max() >= up), bool(path.min() <= down)
        call = 0.0 if ko_up else max(perf, 0.0)
        put = 0.0 if ko_dn else max(-perf, 0.0)
        pay = 1 + part * (call + put)
        rows[d.date()] = {"Underlying ER performance": perf, "Highest": path.max() - 1,
                          "Lowest": path.min() - 1, "Up barrier hit": ko_up,
                          "Down barrier hit": ko_dn, "Payoff": pay,
                          "Annualised return": pay ** (1 / T) - 1}
    return pd.DataFrame(rows).T


def notes_summary(notes: pd.DataFrame) -> dict:
    r = notes["Annualised return"].astype(float)
    return {"Notes": len(notes), "Average a year": r.mean(), "Median a year": r.median(),
            "Worst a year": r.min(), "Best a year": r.max(),
            "Notes with a gain": float((notes["Payoff"].astype(float) > 1 + 1e-9).mean()),
            "Up barrier hit": float(notes["Up barrier hit"].astype(bool).mean()),
            "Down barrier hit": float(notes["Down barrier hit"].astype(bool).mean())}


def barrier_grid(er: dict, rate: float, maturities=(1, 2), ups=(1.07, 1.10, 1.15, 1.20, 1.25),
                 downs=(0.93, 0.90, 0.85)) -> pd.DataFrame:
    """Participation and backtest of every barrier pair, for each underlying.
    er: {name: (ER daily returns, pricing vol)}."""
    rows = []
    for T in maturities:
        for name, (s, vol) in er.items():
            for up in ups:
                for dn in downs:
                    t = twin_win_terms(vol, rate, T=T, up=up, down=dn)
                    sm = notes_summary(historical_notes(s, t["Participation"], T, up, dn))
                    rows.append({"Maturity (years)": T, "Underlying": name,
                                 "Up barrier": f"+{up - 1:.0%}", "Down barrier": f"-{1 - dn:.0%}",
                                 "Participation": t["Participation"],
                                 "P(up barrier hit), priced": t["P(up barrier hit)"],
                                 "Up barrier hit, realised": sm["Up barrier hit"],
                                 "Average a year": sm["Average a year"],
                                 "Median a year": sm["Median a year"],
                                 "Notes with a gain": sm["Notes with a gain"], "Notes": sm["Notes"]})
    return pd.DataFrame(rows)
