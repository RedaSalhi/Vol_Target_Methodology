"""Central configuration for the US Tech Volatility-Targeting project.

Every number that drives the backtest lives here so the group can change a
parameter in one place and re-run `python run_backtest.py`.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "output"
FIG_DIR = OUTPUT_DIR / "figures"

# ---------------------------------------------------------------------------
# Investment universe
# ---------------------------------------------------------------------------
# Rule (fixed ex-ante, as of 31-Dec-2015): the 20 largest US-listed technology
# and internet-platform companies by market capitalisation at that date.
# The list deliberately keeps the names that later *underperformed*
# (INTC, IBM, CSCO, QCOM...) and does NOT add later winners that were small
# in 2015 (e.g. AMD, TSLA, PLTR). This is what limits survivorship bias:
# we only use information an investor had on 31-Dec-2015.
# -> TODO for the group: cross-check against a Dec-2015 Nasdaq-100 / S&P 500
#    IT constituent list and document the source on the "Universe" slide.
UNIVERSE = {
    "AAPL": "Hardware",
    "MSFT": "Software",
    "GOOGL": "Internet",
    "AMZN": "Internet / Cloud",
    "META": "Internet",
    "ORCL": "Software",
    "INTC": "Semiconductors",
    "CSCO": "Hardware / Networking",
    "IBM": "IT Services",
    "QCOM": "Semiconductors",
    "TXN": "Semiconductors",
    "AVGO": "Semiconductors",
    "ADBE": "Software",
    "CRM": "Software",
    "NFLX": "Internet",
    "PYPL": "Payments / Internet",
    "ACN": "IT Services",
    "NVDA": "Semiconductors",
    "AMAT": "Semiconductors",
    "MU": "Semiconductors",
}

BENCHMARK = "QQQ"        # Investable proxy for the Nasdaq-100 (total return)
BENCHMARK_NAME = "Nasdaq-100 (QQQ)"

# ---------------------------------------------------------------------------
# Comparison universe: US Health Care Equipment
# ---------------------------------------------------------------------------
# Same rule: the largest US-listed health care equipment companies at
# 31-Dec-2015. Seven of them are no longer listed and have no Yahoo Finance
# history (acquired or taken private): St. Jude Medical (STJ, 2017), C.R. Bard
# (BCR, 2017), Varian (VAR, 2021), Hill-Rom (HRC, 2021), Abiomed (ABMD, 2022),
# Hologic (HOLX) and Masimo (MASI). They are left out, which is a survivorship
# bias that must be disclosed; most were bought at a premium.
HEALTH_UNIVERSE = {
    "ABT": "Diversified devices",
    "MDT": "Diversified devices",
    "SYK": "Orthopaedics / surgical",
    "BDX": "Medical supplies",
    "BSX": "Cardiovascular",
    "ISRG": "Surgical robotics",
    "ZBH": "Orthopaedics",
    "BAX": "Hospital products",
    "EW": "Heart valves",
    "IDXX": "Diagnostics",
    "RMD": "Respiratory",
    "TFX": "Medical supplies",
    "STE": "Sterilisation",
    "DXCM": "Diabetes monitoring",
}
HEALTH_BENCHMARK = "IHI"    # iShares U.S. Medical Devices ETF (total return)
HEALTH_BENCHMARK_NAME = "Medical devices (IHI)"
RISK_FREE = "^IRX"       # 13-week US T-bill yield (annualised, in %)

# ---------------------------------------------------------------------------
# Backtest window
# ---------------------------------------------------------------------------
DATA_START = "2013-01-01"   # extra history = warm-up for vol estimates/thresholds
BACKTEST_START = "2016-01-04"
BACKTEST_END = None         # None = latest available date

# ---------------------------------------------------------------------------
# Strategy parameters
# ---------------------------------------------------------------------------
TRADING_DAYS = 252
REBALANCE_FREQ = "W-FRI"    # weekly, on the last trading day of each week
VOL_WINDOW = 20             # days used for realised volatility (base case)
MAX_LEVERAGE = 1.0          # long-only, no borrowing: exposure capped at 100%
MIN_EXPOSURE = 0.0
VOL_TARGET = 0.15           # the single volatility target of the mandate
TC_BPS = 10                 # one-way transaction cost, bps of traded notional

# Concentrated "Top-5" variant: at every rebalance we re-rank the full
# 20-stock universe on past momentum and hold only the N_SELECT best names.
# Momentum at t = P[t - skip] / P[t - skip - window] - 1, computed with prices
# up to and including t only (no look-ahead).
# Weighting rules (index-style):
#   1. w_i = m_i / sum(m_j) over the selected names (momentum-proportional);
#   2. cap of MAX_WEIGHT per name, excess redistributed pro rata to the others;
#   3. if any selected name has momentum <= 0, fall back to equal weights.
N_SELECT = 5
MOMENTUM_WINDOW = 126       # ~6 months (base case); 63 = 3 months in robustness
MOMENTUM_SKIP = 0           # days skipped at the end of the window (0 = none)
TOP_WEIGHTING = "momentum"  # "momentum" or "equal"
MAX_WEIGHT = 0.40          # per-stock cap inside the Top-5 basket (None = no cap)
TOP_SUFFIX = " | Top-5"     # appended to strategy names of the Top-5 variant

# Conditional vol target (S3): only de-risk when the estimated vol is above the
# 80th percentile of its own history (expanding window -> no look-ahead).
COND_QUANTILE = 0.80
COND_MIN_HISTORY = 252

# Market episodes highlighted on the exposure chart and in the episode table
EPISODES = {
    "COVID crash": ("2020-02-19", "2020-03-23"),
    "2022 tech sell-off": ("2021-11-19", "2022-12-28"),
    "2023-24 AI rally": ("2023-01-03", "2024-07-10"),
    "Aug-2024 carry unwind": ("2024-07-11", "2024-08-07"),
    "Apr-2025 tariff shock": ("2025-02-19", "2025-04-08"),
}
