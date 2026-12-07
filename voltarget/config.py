"""Central configuration of the Equilibre US Tech Risk Control 5.5% Index.

Every number that drives the index lives here, so the group can change a
parameter in one place and re-run `python run_backtest.py`.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "output"
FIG_DIR = OUTPUT_DIR / "figures"

INDEX_NAME = "Equilibre US Tech Risk Control 5.5% Index"
INDEX_SHORT = "Equilibre Tech 5.5"

# ---------------------------------------------------------------------------
# Universe: four US technology sector sub-indices
# ---------------------------------------------------------------------------
# Rule (fixed ex-ante, as of 31-Dec-2015): the 20 largest US-listed technology
# and internet-platform companies by market capitalisation at that date.
# The list keeps names that later lagged (Intel, IBM, Cisco, Qualcomm) and does
# not add later winners that were small in 2015 (AMD, Tesla, Palantir): only
# information available on 31-Dec-2015 is used (limits survivorship bias).
# Each stock belongs to exactly one sector sub-index.
SECTORS = {
    "Semiconductors": ["NVDA", "AVGO", "INTC", "QCOM", "TXN", "AMAT", "MU"],
    "Software": ["MSFT", "ORCL", "ADBE", "CRM"],
    "Internet": ["GOOGL", "AMZN", "META", "NFLX", "PYPL"],
    "Hardware & IT services": ["AAPL", "CSCO", "IBM", "ACN"],
}
NAMES = {
    "NVDA": "Nvidia", "AVGO": "Broadcom", "INTC": "Intel", "QCOM": "Qualcomm",
    "TXN": "Texas Instruments", "AMAT": "Applied Materials", "MU": "Micron",
    "MSFT": "Microsoft", "ORCL": "Oracle", "ADBE": "Adobe", "CRM": "Salesforce",
    "GOOGL": "Alphabet", "AMZN": "Amazon", "META": "Meta Platforms",
    "NFLX": "Netflix", "PYPL": "PayPal", "AAPL": "Apple", "CSCO": "Cisco",
    "IBM": "IBM", "ACN": "Accenture",
}
UNIVERSE = [t for names in SECTORS.values() for t in names]

BENCHMARK = "QQQ"            # investable proxy for the Nasdaq-100 (total return)
BENCHMARK_NAME = "Nasdaq-100"
RISK_FREE = "^IRX"           # 13-week US T-bill yield (annualised, in %)

# ---------------------------------------------------------------------------
# Backtest window
# ---------------------------------------------------------------------------
DATA_START = "2013-01-01"    # warm-up for covariance and volatility estimates
BACKTEST_START = "2016-01-04"
BACKTEST_END = None          # None = latest available date
INDEX_BASE = 100.0           # index level on the last day before BACKTEST_START

# ---------------------------------------------------------------------------
# Index rules
# ---------------------------------------------------------------------------
TRADING_DAYS = 252
REBALANCE_FREQ = "W-FRI"     # weekly, last trading day of each week
SUBINDEX_REBALANCE = "Q"     # sub-indices reset to equal weights each quarter
VOL_TARGET = 0.055           # volatility ceiling of the index
COV_WINDOW = 60              # days of returns used for the ERC covariance matrix
VOL_WINDOWS = (20, 60)       # ex-ante vol = max over these windows (conservative)
MAX_EXPOSURE = 1.0           # sum of equity weights <= 100% (no leverage)
RISK_BUDGETS = None          # None = equal risk contribution of the 4 sectors
TC_BPS = 10                  # replication cost, bps per unit of turnover

# ---------------------------------------------------------------------------
# Comparison strategies
# ---------------------------------------------------------------------------
SINGLE_NAME = "Single-signal 5.5%"   # one equal-weight basket scaled to 5.5%
STATIC_NAME = "Static mix"           # constant equity share, same realised vol
BASKET_NAME = "US Tech 20"           # the 20 stocks, equal weight, fully invested

# Market episodes highlighted on charts and in the episode table
EPISODES = {
    "COVID crash": ("2020-02-19", "2020-03-23"),
    "2022 tech sell-off": ("2021-11-19", "2022-12-28"),
    "2023-24 AI rally": ("2023-01-03", "2024-07-10"),
    "Aug-2024 carry unwind": ("2024-07-11", "2024-08-07"),
    "Apr-2025 tariff shock": ("2025-02-19", "2025-04-08"),
}

# ---------------------------------------------------------------------------
# Structured product: 2-year capital-protected twin win on the index (ER version)
#   100 zero-coupon + P x [call up-and-out + put down-and-out], both at the money
# ---------------------------------------------------------------------------
NOTE_MATURITY = 2            # years
NOTE_FEES = 0.01             # distribution and structuring fees, per year
NOTE_UP_BARRIER = 1.20       # call leg knocked out at +20% (daily close)
NOTE_DOWN_BARRIER = 0.93     # put leg knocked out at -7% (daily close)
INDEX_PRICING_VOL = 0.07     # dealer vol for the index: 5.5% target + 1.5% buffer
NOTE_RATE = None             # None = latest 3-month T-bill yield in the data
NASDAQ_PRICING_VOL = 0.22    # implied vol used for the Nasdaq-100 comparison
MC_PATHS = 200_000           # Monte Carlo paths (half antithetic), daily steps
MC_SEED = 2027               # fixed seed: every run gives the same prices
