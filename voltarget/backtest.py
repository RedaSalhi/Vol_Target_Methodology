"""Index engine of the Equilibre US Tech Risk Control 5.5% Index.

Index construction, at the close of every rebalancing day t (weekly, Friday):
  1. Four sector sub-indices (equal weight inside, reset each quarter) give the
     daily returns of the underlying indices.
  2. Their covariance matrix is estimated on the last COV_WINDOW daily returns.
  3. Relative weights x are set so that each sector contributes the same share
     of risk (equal risk contribution, ERC). They use both the volatility of each
     sector and the correlation between sectors.
  4. The ex-ante volatility of that sector mix is the maximum of its 20-day and
     60-day estimates. Exposure k = min(100%, 5.5% / ex-ante vol).
  5. Final weights w = k * x; the remainder 1 - k is held in 3-month T-bills.

Timeline (no look-ahead): weights decided with data up to the close of t are
traded at that close and earn returns from t+1. Weights drift between
rebalancing days; turnover and costs are measured against drifted weights.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as C


# ---------------------------------------------------------------------------
# Sub-indices
# ---------------------------------------------------------------------------
def _period_starts(index: pd.DatetimeIndex, freq: str) -> np.ndarray:
    """True on the first trading day of each period (e.g. each quarter)."""
    p = index.to_period(freq)
    first = np.zeros(len(index), dtype=bool)
    first[1:] = p[1:] != p[:-1]
    return first


def basket_returns(stock_prices: pd.DataFrame, freq: str = C.SUBINDEX_REBALANCE
                   ) -> tuple[pd.Series, pd.Series]:
    """Daily return of an equal-weight basket reset at the start of every period
    (weights drift in between), and its one-way turnover on each reset day.

    The reset uses the closing prices of the last day of the previous period,
    so a new period starts with equal weights over the stocks priced then."""
    R = stock_prices.pct_change(fill_method=None).to_numpy()
    avail = stock_prices.notna().to_numpy()
    reset = _period_starts(stock_prices.index, freq)
    out, to = np.zeros(len(R)), np.zeros(len(R))
    w = None
    for t in range(1, len(R)):
        if w is None or reset[t]:
            new = avail[t - 1] / avail[t - 1].sum()
            if w is not None:
                to[t - 1] = np.abs(new - w).sum()
            w = new
        r = np.nan_to_num(R[t])
        g = w @ r
        out[t] = g
        w = w * (1 + r) / (1 + g)
    idx = stock_prices.index
    return pd.Series(out, index=idx), pd.Series(to, index=idx)


def sector_returns(stock_prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily returns and reset-day turnover of the four sector sub-indices."""
    rets, tos = {}, {}
    for sector, tickers in C.SECTORS.items():
        rets[sector], tos[sector] = basket_returns(stock_prices[tickers])
    return pd.DataFrame(rets), pd.DataFrame(tos)


# ---------------------------------------------------------------------------
# Risk model
# ---------------------------------------------------------------------------
def erc_weights(cov: np.ndarray, budgets: np.ndarray | None = None,
                n_iter: int = 200, tol: float = 1e-12) -> np.ndarray:
    """Risk-budgeting weights (sum to 1): each asset i contributes budgets[i] of the
    portfolio variance. Equal budgets give equal risk contribution (ERC).

    Solves min 0.5 x'Cx - sum b_i ln x_i by cyclical coordinate descent; the
    first-order condition x_i (Cx)_i = b_i is exactly 'risk contribution = budget'
    and has a unique positive solution for any valid covariance matrix."""
    n = len(cov)
    b = np.full(n, 1.0 / n) if budgets is None else np.asarray(budgets, float)
    x = b / np.sqrt(np.diag(cov))
    for _ in range(n_iter):
        x_old = x.copy()
        for i in range(n):
            c = cov[i] @ x - cov[i, i] * x[i]
            x[i] = (-c + np.sqrt(c * c + 4 * cov[i, i] * b[i])) / (2 * cov[i, i])
        if np.abs(x - x_old).max() < tol:
            break
    return x / x.sum()


def relative_weights(cov: np.ndarray, method: str = "erc",
                     budgets=None) -> np.ndarray:
    """Relative sector weights x (sum to 1) from the covariance matrix."""
    if method == "erc":
        return erc_weights(cov, budgets)
    if method == "inverse_vol":
        iv = 1 / np.sqrt(np.diag(cov))
        return iv / iv.sum()
    if method == "equal":
        return np.full(len(cov), 1.0 / len(cov))
    raise ValueError(method)


def risk_contributions(x: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Share of portfolio variance coming from each asset (sums to 1)."""
    m = cov @ x
    return x * m / (x @ m)


# ---------------------------------------------------------------------------
# Results container
# ---------------------------------------------------------------------------
@dataclass
class Result:
    name: str
    returns: pd.Series            # daily returns, net of costs
    gross_returns: pd.Series      # daily returns before costs
    exposure: pd.Series           # equity exposure held during each day
    turnover: pd.Series           # turnover traded at each close
    costs: pd.Series              # cost drag at each close (as a return)
    weights: pd.DataFrame = field(repr=False, default=None)   # weights held each day

    @property
    def nav(self) -> pd.Series:
        return (1 + self.returns).cumprod()

    @property
    def level(self) -> pd.Series:
        return C.INDEX_BASE * self.nav


def rebalance_dates(index: pd.DatetimeIndex, freq: str | None = C.REBALANCE_FREQ
                    ) -> pd.DatetimeIndex:
    """Last trading day of each period; freq=None means every day."""
    if freq is None:
        return index
    s = pd.Series(index, index=index)
    return pd.DatetimeIndex(s.groupby(index.to_period(freq)).max().values)


# ---------------------------------------------------------------------------
# Target weights
# ---------------------------------------------------------------------------
def risk_control_targets(asset_returns: pd.DataFrame, dates: pd.DatetimeIndex,
                         target: float = C.VOL_TARGET, cov_window: int = C.COV_WINDOW,
                         vol_windows=C.VOL_WINDOWS, max_exposure: float = C.MAX_EXPOSURE,
                         method: str = "erc", budgets=C.RISK_BUDGETS
                         ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Target weights on each rebalancing date, and the diagnostics behind them.

    Uses only returns up to and including the rebalancing date."""
    R = asset_returns.fillna(0.0)
    cols = list(R.columns)
    pos = R.index.get_indexer(dates)
    A = C.TRADING_DAYS
    need = max(cov_window, *vol_windows)
    targets, diag = {}, {}
    arr = R.to_numpy()
    for d, t in zip(dates, pos):
        if t + 1 < need:
            continue
        cov = np.atleast_2d(np.cov(arr[t + 1 - cov_window:t + 1].T)) * A
        x = relative_weights(cov, method, budgets)
        vols = {}
        for wdw in vol_windows:
            cw = np.atleast_2d(np.cov(arr[t + 1 - wdw:t + 1].T)) * A
            vols[wdw] = float(np.sqrt(x @ cw @ x))
        sigma = max(vols.values())
        k = min(max_exposure, target / sigma)
        targets[d] = k * x
        sd = np.sqrt(np.diag(cov))
        corr = cov / np.outer(sd, sd)
        n = len(cols)
        avg_corr = (corr.sum() - n) / (n * (n - 1)) if n > 1 else np.nan
        rc = risk_contributions(x, cov)
        diag[d] = {
            **{f"x {c}": v for c, v in zip(cols, x)},
            **{f"w {c}": k * v for c, v in zip(cols, x)},
            **{f"vol {c}": v for c, v in zip(cols, sd)},
            **{f"rc {c}": v for c, v in zip(cols, rc)},
            **{f"sigma {w}d": v for w, v in vols.items()},
            "sigma hat": sigma, "exposure": k, "cash": 1 - k, "avg corr": avg_corr,
        }
    return pd.DataFrame(targets, index=cols).T, pd.DataFrame(diag).T


# ---------------------------------------------------------------------------
# Portfolio simulation
# ---------------------------------------------------------------------------
def run_portfolio(name: str, asset_returns: pd.DataFrame, rf_daily: pd.Series,
                  targets: pd.DataFrame, start: str = C.BACKTEST_START,
                  tc_bps: float = C.TC_BPS, inner_turnover: pd.DataFrame | None = None
                  ) -> Result:
    """Simulate weights `targets` (set on their dates) plus T-bills for the rest.

    inner_turnover: turnover generated inside each asset (sub-index resets); it is
    charged in proportion to the weight held in that asset."""
    R = asset_returns.fillna(0.0)
    idx = R.index
    first = idx.searchsorted(pd.Timestamp(start))
    if first == 0:
        raise ValueError("Need at least one day of history before the start date")
    Rv = R.to_numpy()
    rf = rf_daily.reindex(idx).fillna(0.0).to_numpy()
    T = targets.reindex(columns=R.columns).fillna(0.0)
    tmap = {idx.get_loc(d): T.loc[d].to_numpy() for d in T.index if d in idx}
    inner = (inner_turnover.reindex(index=idx, columns=R.columns).fillna(0.0).to_numpy()
             if inner_turnover is not None else np.zeros_like(Rv))
    tc = tc_bps / 1e4

    # initial portfolio: latest target available at the day before the start
    init = max((t for t in tmap if t <= first - 1), default=None)
    if init is None:
        raise ValueError("No target weights before the start date")
    w = tmap[init].copy()
    w_cash = 1.0 - w.sum()

    n = len(idx) - first
    net, gross_r, expo, tov, cst = (np.zeros(n) for _ in range(5))
    held = np.zeros((n, Rv.shape[1]))
    for k, t in enumerate(range(first, len(idx))):
        r = Rv[t]
        held[k] = w
        expo[k] = w.sum()
        g = w @ r + w_cash * rf[t]
        w = w * (1 + r) / (1 + g)
        w_cash = w_cash * (1 + rf[t]) / (1 + g)
        to = float(w @ inner[t])                    # sub-index resets at this close
        if t in tmap:
            target = tmap[t]
            to += float(np.abs(target - w).sum())
            w, w_cash = target.copy(), 1.0 - target.sum()
        cost = to * tc
        gross_r[k], net[k] = g, (1 + g) * (1 - cost) - 1
        tov[k], cst[k] = to, cost

    days = idx[first:]
    s = lambda a: pd.Series(a, index=days)
    return Result(name, s(net), s(gross_r), s(expo), s(tov), s(cst),
                  weights=pd.DataFrame(held, index=days, columns=R.columns))


def buy_and_hold(name: str, prices: pd.Series) -> Result:
    """A fully invested position in one price series, no trading and no costs."""
    r = prices.pct_change(fill_method=None)
    r = r[r.index >= pd.Timestamp(C.BACKTEST_START)].fillna(0.0)
    z = pd.Series(0.0, index=r.index)
    return Result(name, r, r, pd.Series(1.0, index=r.index), z, z,
                  weights=pd.DataFrame({name: 1.0}, index=r.index))


# ---------------------------------------------------------------------------
# Everything at once
# ---------------------------------------------------------------------------
def run_all(stocks: pd.DataFrame, bench: pd.Series, rf: pd.Series,
            cov_window: int = C.COV_WINDOW, vol_windows=C.VOL_WINDOWS,
            tc_bps: float = C.TC_BPS, freq: str | None = C.REBALANCE_FREQ,
            method: str = "erc", target: float = C.VOL_TARGET,
            comparisons: bool = True) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Run the index and its comparison strategies.

    Returns ({name: Result}, diagnostics of the index at each rebalancing date,
    daily returns of the four sector sub-indices)."""
    sec_r, sec_to = sector_returns(stocks)
    dates = rebalance_dates(sec_r.index, freq)
    targets, diag = risk_control_targets(sec_r, dates, target, cov_window,
                                         vol_windows, method=method)
    results = {C.INDEX_SHORT: run_portfolio(C.INDEX_SHORT, sec_r, rf, targets,
                                            tc_bps=tc_bps, inner_turnover=sec_to)}
    if not comparisons:
        return results, diag, sec_r

    bsk_r, bsk_to = basket_returns(stocks)
    bsk = bsk_r.to_frame(C.BASKET_NAME)
    bto = bsk_to.to_frame(C.BASKET_NAME)
    single_t, _ = risk_control_targets(bsk, dates, target, cov_window, vol_windows)
    results[C.SINGLE_NAME] = run_portfolio(C.SINGLE_NAME, bsk, rf, single_t,
                                           tc_bps=tc_bps, inner_turnover=bto)
    # Static mix: constant equity share chosen (with hindsight) so that its
    # realised volatility over the backtest equals the index's.
    idx_vol = results[C.INDEX_SHORT].returns.std()
    bsk_vol = bsk_r.loc[C.BACKTEST_START:].std()
    k_bar = min(1.0, idx_vol / bsk_vol)
    for _ in range(3):
        static_t = pd.DataFrame({C.BASKET_NAME: k_bar}, index=single_t.index)
        trial = run_portfolio(C.STATIC_NAME, bsk, rf, static_t, tc_bps=tc_bps,
                              inner_turnover=bto)
        k_bar *= idx_vol / trial.returns.std()
    results[C.STATIC_NAME] = run_portfolio(C.STATIC_NAME, bsk, rf, static_t,
                                           tc_bps=tc_bps, inner_turnover=bto)
    full_t = pd.DataFrame({C.BASKET_NAME: 1.0}, index=single_t.index[:1])
    results[C.BASKET_NAME] = run_portfolio(C.BASKET_NAME, bsk, rf, full_t,
                                           tc_bps=tc_bps, inner_turnover=bto)
    results[C.BENCHMARK_NAME] = buy_and_hold(C.BENCHMARK_NAME, bench)
    return results, diag, sec_r
