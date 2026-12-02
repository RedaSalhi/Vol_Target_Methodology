"""Presentation-ready charts (PNG, 200 dpi)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd

from . import config as C
from .metrics import drawdown_series

# Fixed categorical order (validated reference palette) - colour follows the
# strategy, never its rank. Benchmark is a neutral dashed grey.
COLORS = {
    "S1 Buy & Hold": "#257de0",
    "S2 Vol Target 15%": "#00b894",
    "S3 Conditional VT": "#ee7fac",
    "Nasdaq-100 (QQQ)": "#7a7a7a",
    "Medical devices (IHI)": "#7a7a7a",
}
BENCH_NAMES = ("Nasdaq-100 (QQQ)", "Medical devices (IHI)")
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
EPISODE_FILL = "#ec4647"

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 200, "font.size": 10,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "axes.titlecolor": TEXT,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 1.6,
})


def _base(name: str) -> str:
    """Strategy name without the universe suffix (e.g. ' | Top-5')."""
    return name.split(" | ")[0]


def _color(name):
    return COLORS.get(_base(name), TEXT2)


def _style(name):
    return dict(color=_color(name), lw=1.6,
                ls="--" if name in BENCH_NAMES else "-")


def _shade_episodes(ax, labels: bool = True):
    for label, (a, b) in C.EPISODES.items():
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=EPISODE_FILL, alpha=0.07, lw=0)
        if labels:
            ax.annotate(label, (pd.Timestamp(a), 1.0), xycoords=("data", "axes fraction"),
                        xytext=(2, -2), textcoords="offset points", fontsize=7,
                        color=TEXT2, va="top", rotation=90)


_TAG = ""      # file-name tag and title prefix, set by make_all
_LABEL = ""


def _title(ax, text):
    ax.set_title(f"{_LABEL}{text}")


def _save(fig, name):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    stem, ext = name.rsplit(".", 1)
    fig.savefig(C.FIG_DIR / f"{stem}{_TAG}.{ext}", bbox_inches="tight")
    plt.close(fig)


def _direct_labels(ax, series: dict, fmt):
    """Label each line at its right end (identity never relies on colour alone)."""
    ends = sorted(((s.iloc[-1], n) for n, s in series.items()), reverse=True)
    for y, n in ends:
        ax.annotate(f"{n.split(' ')[0]}  {fmt(y)}", (series[n].index[-1], y),
                    xytext=(6, 0), textcoords="offset points", fontsize=8,
                    color=TEXT, va="center")


def cumulative(results: dict):
    fig, ax = plt.subplots(figsize=(11, 5.5))
    navs = {n: 100 * r.nav for n, r in results.items()}
    for n, s in navs.items():
        ax.plot(s, label=n, **_style(n))
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    _title(ax, "Growth of $100, net of 10 bp transaction costs (log scale)")
    _direct_labels(ax, navs, lambda v: f"${v:,.0f}")
    ax.legend(loc="upper left", ncol=2, fontsize=9)
    _save(fig, "01_cumulative_performance.png")


def exposure(results: dict, sigma: pd.Series):
    sfx = next((n[len(_base(n)):] for n in results if "S2" in n), "")
    names = ["S2 Vol Target 15%" + sfx, "S3 Conditional VT" + sfx]
    start = results[names[0]].exposure.index[0]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True,
                                   gridspec_kw={"height_ratios": [1, 1.3]})
    s = sigma.loc[start:]
    ax1.plot(s, color=TEXT2, lw=1.2, label="Estimated vol of the basket held (20d)")
    for tgt, n in [(C.VOL_TARGET, "S2 Vol Target 15%")]:
        ax1.axhline(tgt, color=COLORS[n], lw=1.2, ls=":", label=f"{int(tgt*100)}% target")
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    _title(ax1, "Estimated volatility drives the exposure decision")
    ax1.legend(loc="upper right", ncol=4, fontsize=8)
    _shade_episodes(ax1, labels=False)

    for n in names:
        ax2.plot(results[n].exposure, label=n, **_style(n))
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax2.set_ylim(0, 1.05)
    _title(ax2, "Equity exposure L(t) - remainder held in T-bills")
    ax2.legend(loc="lower left", ncol=4, fontsize=8)
    _shade_episodes(ax2)
    _save(fig, "02_exposure_through_time.png")


def rolling_vol(results: dict, window: int = 126):
    fig, ax = plt.subplots(figsize=(11, 5))
    for n, r in results.items():
        ax.plot(r.returns.rolling(window).std() * (C.TRADING_DAYS ** 0.5), label=n, **_style(n))
    for tgt in (C.VOL_TARGET,):
        ax.axhline(tgt, color=TEXT2, lw=0.8, ls=":")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    _title(ax, "Realised volatility (rolling 6 months) vs the 15% target (dotted)")
    ax.legend(loc="upper left", ncol=3, fontsize=8)
    _save(fig, "03_realised_vs_target_vol.png")


def drawdowns(results: dict):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for n, r in results.items():
        ax.plot(drawdown_series(r.returns), label=n, **_style(n))
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    _title(ax, "Drawdown from previous peak")
    ax.legend(loc="lower left", ncol=3, fontsize=8)
    _save(fig, "04_drawdowns.png")


def risk_return(stats: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for n, row in stats.iterrows():
        ax.scatter(row["Ann. volatility"], row["CAGR"], s=80, color=_color(n),
                   edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(f"{n}\nSharpe {row['Sharpe (excess of T-bill)']:.2f}",
                    (row["Ann. volatility"], row["CAGR"]), xytext=(8, -4),
                    textcoords="offset points", fontsize=8, color=TEXT)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Annualised volatility")
    ax.set_ylabel("CAGR")
    _title(ax, "Risk / return, 2016 - today")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    _save(fig, "05_risk_return.png")


def compare_universes(res20: dict, res5: dict, stats20: pd.DataFrame, stats5: pd.DataFrame):
    """20-name basket (solid) vs Top-5 momentum basket (dotted-dashed), S1 and S2."""
    global _TAG, _LABEL
    _TAG, _LABEL = "", ""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2),
                                   gridspec_kw={"width_ratios": [1.6, 1]})
    series = {}
    for res, ls, lab in [(res20, "-", "20 stocks"), (res5, "-.", "Top-5")]:
        for n, r in res.items():
            if _base(n) in ("S1 Buy & Hold", "S2 Vol Target 15%"):
                key = f"{_base(n).split(' ')[0]} {lab}"
                series[key] = 100 * r.nav
                ax1.plot(series[key], color=_color(n), ls=ls, lw=1.6,
                         label=f"{_base(n)} - {lab}")
    q = 100 * res20["Nasdaq-100 (QQQ)"].nav
    ax1.plot(q, **_style("Nasdaq-100 (QQQ)"), label="Nasdaq-100 (QQQ)")
    series["QQQ"] = q
    ax1.set_yscale("log")
    ax1.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax1.set_title("Growth of $100: 20-stock basket vs Top-5 momentum")
    ends = sorted(((s.iloc[-1], k) for k, s in series.items()), reverse=True)
    prev = None                                   # keep labels >= 5% apart (log axis)
    for y, k in ends:
        ly = y if prev is None else min(y, prev / 1.07)
        prev = ly
        ax1.annotate(f"{k}  ${y:,.0f}", (series[k].index[-1], ly), xytext=(6, 0),
                     textcoords="offset points", fontsize=8, color=TEXT, va="center")
    ax1.legend(loc="upper left", fontsize=8)

    for stats, marker, lab in [(stats20, "o", "20 stocks"), (stats5, "D", "Top-5")]:
        for n, row in stats.iterrows():
            if "QQQ" in n and lab == "Top-5":
                continue
            ax2.scatter(row["Ann. volatility"], row["CAGR"], s=60, marker=marker,
                        color=_color(n), edgecolor="white", linewidth=1.5, zorder=3)
            ax2.annotate(f"{_base(n).split(' ')[0] if 'QQQ' not in n else 'QQQ'}",
                         (row["Ann. volatility"], row["CAGR"]), xytext=(6, -3),
                         textcoords="offset points", fontsize=7, color=TEXT2)
    ax2.scatter([], [], marker="o", color=TEXT2, label="20 stocks")
    ax2.scatter([], [], marker="D", color=TEXT2, label="Top-5 momentum")
    ax2.legend(loc="lower right", fontsize=8)
    ax2.xaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax2.set_xlabel("Annualised volatility")
    ax2.set_ylabel("CAGR")
    ax2.set_title("Risk / return")
    ax2.set_xlim(left=0)
    ax2.set_ylim(bottom=0)
    _save(fig, "06_top5_vs_20_stocks.png")


def compare_sectors(tech: dict, health: dict, st_tech: pd.DataFrame, st_health: pd.DataFrame):
    """US tech (solid) vs US health care equipment (dotted), S1 and S2, plus risk/return."""
    global _TAG, _LABEL
    _TAG, _LABEL = "", ""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2),
                                   gridspec_kw={"width_ratios": [1.6, 1]})
    series = {}
    for res, ls, lab in [(tech, "-", "Tech"), (health, ":", "Health")]:
        for base in ("S1 Buy & Hold", "S2 Vol Target 15%"):
            key = f"{base.split(' ')[0]} {lab}"
            series[key] = 100 * res[base].nav
            ax1.plot(series[key], color=COLORS[base], ls=ls, lw=1.8, label=f"{base} - {lab}")
    ax1.set_yscale("log")
    ax1.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax1.set_title("Growth of $100: US tech vs US health care equipment")
    ends = sorted(((s.iloc[-1], k) for k, s in series.items()), reverse=True)
    prev = None
    for y, k in ends:
        ly = y if prev is None else min(y, prev / 1.07)
        prev = ly
        ax1.annotate(f"{k}  ${y:,.0f}", (series[k].index[-1], ly), xytext=(6, 0),
                     textcoords="offset points", fontsize=8, color=TEXT, va="center")
    ax1.legend(loc="upper left", fontsize=8)

    placed = []
    for stats, marker, lab in [(st_tech, "o", "Tech"), (st_health, "s", "Health")]:
        for n, row in stats.iterrows():
            ax2.scatter(row["Ann. volatility"], row["CAGR"], s=60, marker=marker,
                        color=_color(n), edgecolor="white", linewidth=1.5, zorder=3)
            short = "QQQ" if "QQQ" in n else "IHI" if "IHI" in n else n.split(" ")[0]
            pt = (row["Ann. volatility"], row["CAGR"])
            near = sum(abs(pt[0] - q[0]) < 0.006 and abs(pt[1] - q[1]) < 0.006 for q in placed)
            placed.append(pt)
            ax2.annotate(short, pt, xytext=(6, -3 + 9 * near),
                         textcoords="offset points", fontsize=7, color=TEXT2)
    ax2.scatter([], [], marker="o", color=TEXT2, label="US tech")
    ax2.scatter([], [], marker="s", color=TEXT2, label="Health care equipment")
    ax2.legend(loc="lower right", fontsize=8)
    ax2.xaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax2.set_xlabel("Annualised volatility")
    ax2.set_ylabel("CAGR")
    ax2.set_title("Risk / return")
    ax2.set_xlim(left=0)
    ax2.set_ylim(bottom=0)
    _save(fig, "07_tech_vs_health.png")


def exposure_sectors(tech: dict, health: dict):
    """Equity exposure of S2 (15% target) in both sectors."""
    global _TAG, _LABEL
    _TAG, _LABEL = "", ""
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(tech["S2 Vol Target 15%"].exposure, color=COLORS["S2 Vol Target 15%"], lw=1.4,
            label="S2 15% - US tech")
    ax.plot(health["S2 Vol Target 15%"].exposure, color=COLORS["S1 Buy & Hold"], lw=1.4,
            label="S2 15% - Health care equipment")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax.set_ylim(0, 1.05)
    ax.set_title("Equity exposure of the 15% strategy in each sector")
    ax.legend(loc="lower left", ncol=2, fontsize=8)
    _shade_episodes(ax)
    _save(fig, "08_exposure_tech_vs_health.png")


def make_all(results, sigma, stats, tag: str = "", label: str = ""):
    """tag is appended to file names (e.g. '_top5'), label prefixes chart titles."""
    global _TAG, _LABEL
    _TAG, _LABEL = tag, label
    cumulative(results)
    exposure(results, sigma)
    rolling_vol(results)
    drawdowns(results)
    risk_return(stats)
