"""Volatility-targeting backtest engine.

Timeline convention (no look-ahead):
  * At the close of rebalance day t we observe prices up to and including t,
    estimate volatility sigma_hat_t and set the exposure L_t = target / sigma_hat_t.
  * We trade at that close; the new weights earn returns from day t+1 onwards.
  * Between rebalances, weights drift with prices (we do NOT assume a free
    daily rebalance). Turnover and costs are measured against drifted weights.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as C


# ---------------------------------------------------------------------------
# Volatility estimators (all annualised, all use data up to and including t)
# ---------------------------------------------------------------------------
def realised_vol(returns: pd.Series, window: int = C.VOL_WINDOW) -> pd.Series:
    return returns.rolling(window, min_periods=window).std() * np.sqrt(C.TRADING_DAYS)


def ewma_vol(returns: pd.Series, lam: float = 0.94) -> pd.Series:
    """RiskMetrics EWMA volatility: s2_t = lam*s2_{t-1} + (1-lam)*r_t^2."""
    var = (returns ** 2).ewm(alpha=1 - lam, adjust=False).mean()
    return np.sqrt(var * C.TRADING_DAYS)


# ---------------------------------------------------------------------------
# Exposure rules L_t
# ---------------------------------------------------------------------------
def exposure_buy_hold(sigma: pd.Series) -> pd.Series:
    return pd.Series(1.0, index=sigma.index)


def exposure_vol_target(sigma: pd.Series, target: float) -> pd.Series:
    """L_t = sigma_target / sigma_hat_t, capped to [MIN_EXPOSURE, MAX_LEVERAGE]."""
    return (target / sigma).clip(C.MIN_EXPOSURE, C.MAX_LEVERAGE)


def exposure_conditional(sigma: pd.Series, q: float = C.COND_QUANTILE,
                         min_hist: int = C.COND_MIN_HISTORY) -> pd.Series:
    """Fully invested unless vol is in its top (1-q) historical regime.

    The threshold is the expanding q-quantile of sigma_hat (only past data).
    In the high-vol regime we scale exposure so that the ex-ante vol is
    brought back down to the threshold: L_t = threshold_t / sigma_hat_t.
    """
    threshold = sigma.expanding(min_periods=min_hist).quantile(q)
    lev = (threshold / sigma).where(sigma > threshold, 1.0)
    return lev.clip(C.MIN_EXPOSURE, C.MAX_LEVERAGE)


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------
@dataclass
class Result:
    name: str
    returns: pd.Series          # daily net returns
    gross_returns: pd.Series    # daily returns before transaction costs
    exposure: pd.Series         # risky exposure held during each day
    turnover: pd.Series         # one-way turnover traded at each close
    costs: pd.Series            # cost drag (as a return) at each close
    target_exposure: pd.Series = field(repr=False, default=None)

    @property
    def nav(self) -> pd.Series:
        return (1 + self.returns).cumprod()


def rebalance_dates(index: pd.DatetimeIndex, freq: str = C.REBALANCE_FREQ) -> pd.DatetimeIndex:
    """Last trading day of each period (e.g. each week)."""
    periods = index.to_period(freq[0] if freq.startswith(("M", "Q")) else freq)
    s = pd.Series(index, index=index)
    return pd.DatetimeIndex(s.groupby(periods).max().values)


def equal_weight_returns(stock_returns: pd.DataFrame) -> pd.Series:
    """Daily return of a constantly equal-weighted basket of available stocks.
    Used only as the input series for the volatility estimate."""
    return stock_returns.mean(axis=1, skipna=True)


# ---------------------------------------------------------------------------
# Top-N momentum selection
# ---------------------------------------------------------------------------
def momentum(stock_prices: pd.DataFrame, window: int = C.MOMENTUM_WINDOW,
             skip: int = C.MOMENTUM_SKIP) -> pd.DataFrame:
    """Past return over `window` days, ending `skip` days before t (uses data <= t)."""
    p = stock_prices.shift(skip)
    return p / p.shift(window) - 1


def top_n_selection(stock_prices: pd.DataFrame, n: int = C.N_SELECT,
                    window: int = C.MOMENTUM_WINDOW,
                    skip: int = C.MOMENTUM_SKIP) -> pd.DataFrame:
    """Boolean mask (day x stock): True for the n names with the highest momentum
    on that day. Days where fewer than n names have a momentum score are all False."""
    mom = momentum(stock_prices, window, skip)
    rank = mom.rank(axis=1, ascending=False, method="first")
    enough = mom.notna().sum(axis=1) >= n
    return (rank <= n) & mom.notna() & enough.to_numpy()[:, None]


def cap_weights(w: np.ndarray, cap: float | None) -> np.ndarray:
    """Index-style capping: no weight above `cap`; the excess is redistributed to the
    uncapped names in proportion to their weights, repeated until all are <= cap."""
    if cap is None or w.sum() == 0 or cap * (w > 0).sum() < 1:
        return w
    w = w / w.sum()
    for _ in range(len(w)):
        over = w > cap + 1e-12
        if not over.any():
            break
        free = (w > 0) & ~over & (w < cap)
        excess = (w[over] - cap).sum()
        w[over] = cap
        if not free.any():
            break
        w[free] += excess * w[free] / w[free].sum()
    return w


def top_n_weights(stock_prices: pd.DataFrame, n: int = C.N_SELECT,
                  window: int = C.MOMENTUM_WINDOW, skip: int = C.MOMENTUM_SKIP,
                  weighting: str = C.TOP_WEIGHTING,
                  cap: float | None = C.MAX_WEIGHT) -> pd.DataFrame:
    """Target weights (day x stock, each row sums to 1, or 0 if no selection).

    weighting="momentum": w_i = m_i / sum(m_j) over the n selected names, then
        capped at `cap` (excess redistributed pro rata). If any selected name has
        a momentum <= 0, proportional weights are meaningless -> equal weights.
    weighting="equal": 1/n each."""
    sel = top_n_selection(stock_prices, n, window, skip)
    mom = momentum(stock_prices, window, skip).where(sel).to_numpy()
    S = sel.to_numpy()
    W = np.zeros(S.shape)
    for t in range(len(S)):
        names = S[t]
        if not names.any():
            continue
        m = mom[t, names]
        if weighting == "momentum" and (m > 0).all():
            w = cap_weights(m / m.sum(), cap)
        else:
            w = np.full(names.sum(), 1.0 / names.sum())
        W[t, names] = w
    return pd.DataFrame(W, index=stock_prices.index, columns=stock_prices.columns)


def selected_basket_vol(stock_returns: pd.DataFrame, weights: pd.DataFrame,
                        estimator: str = "rolling", window: int = C.VOL_WINDOW,
                        lam: float = 0.94, ewma_len: int = 250) -> pd.Series:
    """Ex-ante vol of the basket we would buy at t: the names and weights chosen at t,
    evaluated on their past daily returns (up to and including t).
    This is the vol of the portfolio we are about to hold, not of the old one."""
    R = stock_returns.to_numpy()
    Wt = weights.to_numpy()
    n_days = len(R)
    out = np.full(n_days, np.nan)
    if estimator == "ewma":
        decay = (1 - lam) * lam ** np.arange(ewma_len)[::-1]   # newest gets (1-lam)
    lb = ewma_len if estimator == "ewma" else window
    for t in range(lb - 1, n_days):
        names = Wt[t] > 0
        if not names.any():
            continue
        window_r = R[t + 1 - lb:t + 1][:, names]
        w = Wt[t, names]
        ok = ~np.isnan(window_r)
        wsum = ok @ w
        if (wsum == 0).any():                       # a day with no data at all
            continue
        basket = np.nan_to_num(window_r) @ w / wsum  # renormalise over names with data
        if estimator == "ewma":
            out[t] = np.sqrt((decay * basket ** 2).sum() * C.TRADING_DAYS)
        else:
            out[t] = basket.std(ddof=1) * np.sqrt(C.TRADING_DAYS)
    return pd.Series(out, index=stock_returns.index)


def run_strategy(name: str, stock_prices: pd.DataFrame, rf_daily: pd.Series,
                 exposure: pd.Series, start: str = C.BACKTEST_START,
                 tc_bps: float = C.TC_BPS, freq: str = C.REBALANCE_FREQ,
                 weights: pd.DataFrame | None = None) -> Result:
    """Simulate a portfolio = L_t x (tech basket) + (1-L_t) x T-bills.

    weights=None: equal weight across all available stocks.
    weights given (day x stock, rows summing to 1): on each rebalance day the basket
    is set to those weights (names with weight 0 are sold)."""
    rets = stock_prices.pct_change(fill_method=None)
    idx = rets.index
    start_ts = pd.Timestamp(start)
    first = idx.searchsorted(start_ts)
    if first == 0:
        raise ValueError("Need at least one day of history before the start date")

    reb = set(rebalance_dates(idx[first - 1:], freq))
    reb.add(idx[first - 1])                         # initial investment
    tc = tc_bps / 1e4
    R = rets.to_numpy()
    avail = stock_prices.notna().to_numpy()
    if weights is None:
        Wt = avail.astype(float)
    else:
        Wt = weights.reindex(idx).fillna(0.0).to_numpy() * avail
    L = exposure.reindex(idx).ffill().to_numpy()
    rf = rf_daily.reindex(idx).fillna(0.0).to_numpy()

    n_days = len(idx) - first
    out_net, out_gross = np.zeros(n_days), np.zeros(n_days)
    out_exp, out_to, out_tc = np.zeros(n_days), np.zeros(n_days), np.zeros(n_days)

    w = np.zeros(R.shape[1])                        # stock weights (start in cash)
    w_cash = 1.0

    def rebalance(t):
        nonlocal w, w_cash
        lev = L[t] if np.isfinite(L[t]) else 0.0
        basket = Wt[t]
        tot = basket.sum()
        target = lev * basket / tot if tot > 0 else np.zeros_like(basket)
        turnover = np.abs(target - w).sum()
        w, w_cash = target, 1.0 - target.sum()
        return turnover, turnover * tc

    rebalance(first - 1)                            # initial cost is ignored (day 0)

    for k, t in enumerate(range(first, len(idx))):
        r = np.nan_to_num(R[t])
        gross = w @ r + w_cash * rf[t]
        out_exp[k] = w.sum()
        # drift
        w = w * (1 + r) / (1 + gross)
        w_cash = w_cash * (1 + rf[t]) / (1 + gross)
        to, cost = (0.0, 0.0)
        if idx[t] in reb:
            to, cost = rebalance(t)
        out_gross[k] = gross
        out_net[k] = (1 + gross) * (1 - cost) - 1
        out_to[k], out_tc[k] = to, cost

    days = idx[first:]
    mk = lambda a: pd.Series(a, index=days)
    return Result(name, mk(out_net), mk(out_gross), mk(out_exp), mk(out_to), mk(out_tc),
                  target_exposure=exposure.reindex(days))


def run_all(stock_prices: pd.DataFrame, bench_prices: pd.Series, rf_daily: pd.Series,
            vol_window: int = C.VOL_WINDOW, estimator: str = "rolling",
            tc_bps: float = C.TC_BPS, n_select: int | None = None,
            mom_window: int = C.MOMENTUM_WINDOW, mom_skip: int = C.MOMENTUM_SKIP,
            weighting: str = C.TOP_WEIGHTING, cap: float | None = C.MAX_WEIGHT,
            suffix: str = "", bench_name: str = C.BENCHMARK_NAME
            ) -> tuple[dict[str, Result], pd.Series]:
    """Run S1-S3 and return ({name: Result}, sigma_hat of the basket held).

    n_select=None: equal-weight the whole universe (20 names).
    n_select=N   : at each rebalance hold only the N highest-momentum names
                   (re-ranked on the full universe every time), weighted by
                   momentum (capped) or equally (weighting="equal")."""
    rets = stock_prices.pct_change(fill_method=None)
    if n_select is None:
        weights = None
        base = equal_weight_returns(rets)
        sigma = ewma_vol(base) if estimator == "ewma" else realised_vol(base, vol_window)
    else:
        weights = top_n_weights(stock_prices, n_select, mom_window, mom_skip, weighting, cap)
        sigma = selected_basket_vol(rets, weights, estimator, vol_window)

    rules = {
        "S1 Buy & Hold": exposure_buy_hold(sigma),
        "S2 Vol Target 15%": exposure_vol_target(sigma, C.VOL_TARGET),
        "S3 Conditional VT": exposure_conditional(sigma),
    }
    results = {n + suffix: run_strategy(n + suffix, stock_prices, rf_daily, e,
                                        tc_bps=tc_bps, weights=weights)
               for n, e in rules.items()}

    # Benchmark: buy & hold the sector ETF (no trading, no costs)
    b = bench_prices.pct_change(fill_method=None)
    b = b[b.index >= pd.Timestamp(C.BACKTEST_START)].fillna(0.0)
    zeros = pd.Series(0.0, index=b.index)
    results[bench_name] = Result(bench_name, b, b, pd.Series(1.0, index=b.index), zeros, zeros)
    return results, sigma
