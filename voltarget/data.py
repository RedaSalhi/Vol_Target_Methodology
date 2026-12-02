"""Data download (Yahoo Finance) with a local CSV cache."""
import pandas as pd
import yfinance as yf

from . import config as C


def load_universe(universe: dict, benchmark: str, cache_name: str,
                  refresh: bool = False) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return (stock prices, benchmark prices, daily risk-free rate) for a universe.

    Prices are adjusted for splits and dividends (total-return prices).
    The download is cached in data/<cache_name> so that results are reproducible
    and the backtest runs offline. Use refresh=True to re-download.
    """
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache = C.DATA_DIR / cache_name
    tickers = list(universe) + [benchmark, C.RISK_FREE]

    if cache.exists() and not refresh:
        px = pd.read_csv(cache, index_col=0, parse_dates=True)
    else:
        px = yf.download(tickers, start=C.DATA_START, end=C.BACKTEST_END,
                         auto_adjust=True, progress=False)["Close"]
        px = px[tickers]
        px.to_csv(cache)

    missing = [t for t in tickers if t not in px.columns or px[t].dropna().empty]
    if missing:
        raise RuntimeError(f"No data downloaded for: {missing}")

    # Keep only days on which the US equity market traded
    px = px[px[benchmark].notna()]
    stocks = px[list(universe)].ffill(limit=5)
    bench = px[benchmark]
    # ^IRX is quoted as an annual discount yield in %; convert to a daily rate
    rf_daily = (px[C.RISK_FREE].ffill() / 100.0) / C.TRADING_DAYS
    return stocks, bench, rf_daily.fillna(0.0)


def load_prices(refresh: bool = False):
    """US technology universe (main case)."""
    return load_universe(C.UNIVERSE, C.BENCHMARK, "prices.csv", refresh)


def load_health_prices(refresh: bool = False):
    """US health care equipment universe (sector comparison)."""
    return load_universe(C.HEALTH_UNIVERSE, C.HEALTH_BENCHMARK, "prices_health.csv", refresh)
