"""Data download (Yahoo Finance) with local CSV caches."""
import pandas as pd
import yfinance as yf

from . import config as C


def load_prices(refresh: bool = False) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return (stock prices, Nasdaq-100 prices, daily risk-free rate).

    Prices are adjusted for splits and dividends (total-return prices).
    The download is cached in data/prices.csv so that results are reproducible
    and the backtest runs offline. Use refresh=True to re-download.
    """
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache = C.DATA_DIR / "prices.csv"
    tickers = C.UNIVERSE + [C.BENCHMARK, C.RISK_FREE]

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

    px = px[px[C.BENCHMARK].notna()]               # US equity trading days only
    stocks = px[C.UNIVERSE].ffill(limit=5)
    bench = px[C.BENCHMARK]
    # ^IRX is quoted as an annual discount yield in %; convert to a daily rate
    rf_daily = (px[C.RISK_FREE].ffill() / 100.0) / C.TRADING_DAYS
    return stocks, bench, rf_daily.fillna(0.0)


def load_adv(refresh: bool = False) -> pd.Series:
    """Average daily traded value (USD) of each stock over the last 12 months.
    Cached in data/adv.csv. Used for the liquidity and capacity analysis."""
    cache = C.DATA_DIR / "adv.csv"
    if cache.exists() and not refresh:
        return pd.read_csv(cache, index_col=0).iloc[:, 0]
    raw = yf.download(C.UNIVERSE, period="1y", auto_adjust=False, progress=False)
    adv = (raw["Close"] * raw["Volume"]).mean().reindex(C.UNIVERSE)
    adv.rename("ADV (USD)").to_csv(cache)
    return adv
