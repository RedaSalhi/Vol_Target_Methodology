"""Charts for the deck, report, factsheet and handbook (PNG, 200 dpi).

Palette: validated categorical slots in fixed order. Colour follows the
strategy (or sector), never its rank. The Nasdaq-100 is a neutral dashed grey.
Lines are direct-labelled so identity never relies on colour alone.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from matplotlib import font_manager

from . import config as C
from .metrics import drawdown_series, monthly_returns, rolling_vol

INK, INK2, GRID = "#0B1E3F", "#4A5568", "#E3E7EE"
ORANGE, BLUE, AQUA, YELLOW, MAGENTA, GREY = ("#f47230", "#257de0", "#00b894",
                                             "#f2a600", "#ee7fac", "#8A94A6")
CASH = "#D9DEE7"
COLORS = {C.INDEX_SHORT: ORANGE, C.BASKET_NAME: BLUE, C.SINGLE_NAME: AQUA,
          C.STATIC_NAME: YELLOW, C.BENCHMARK_NAME: GREY}
SECTOR_COLORS = dict(zip(C.SECTORS, [BLUE, AQUA, YELLOW, MAGENTA]))
EPISODE_FILL = "#0B1E3F"

_fonts = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((f for f in ("Avenir Next", "Avenir", "Helvetica Neue", "DejaVu Sans")
             if f in _fonts), "DejaVu Sans")

FS = {"k": 1.0}          # font scale; > 1 for compact charts printed small
_SUFFIX = {"s": ""}      # file-name suffix of the current pass


def set_scale(k: float = 1.0, suffix: str = ""):
    FS["k"], _SUFFIX["s"] = k, suffix
    base = {"font.size": 13.5, "xtick.labelsize": 12.5, "ytick.labelsize": 12.5,
            "legend.fontsize": 12.5, "axes.labelsize": 13, "axes.titlesize": 15.5}
    plt.rcParams.update({key: v * k for key, v in base.items()})


plt.rcParams.update({
    "font.family": FONT, "figure.dpi": 100, "savefig.dpi": 200, "font.size": 13.5,
    "xtick.labelsize": 12.5, "ytick.labelsize": 12.5, "legend.fontsize": 12.5,
    "axes.labelsize": 13, "xtick.major.pad": 5, "ytick.major.pad": 5,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 15.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 10, "xtick.color": INK, "ytick.color": INK, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.7, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "legend.frameon": False,
    "lines.linewidth": 2.4, "axes.axisbelow": True,
})
set_scale(1.0)

PCT0 = mtick.PercentFormatter(1.0, decimals=0)
PCT1 = mtick.PercentFormatter(1.0, decimals=1)


def _style(name):
    return dict(color=COLORS.get(name, INK2), lw=3.2 if name == C.INDEX_SHORT else 2.2,
                ls="--" if name == C.BENCHMARK_NAME else "-",
                zorder=5 if name == C.INDEX_SHORT else 3)


def _save(fig, name):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    stem, ext = name.rsplit(".", 1)
    fig.savefig(C.FIG_DIR / f"{stem}{_SUFFIX['s']}.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _shade(ax, labels=False):
    for label, (a, b) in C.EPISODES.items():
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=EPISODE_FILL, alpha=0.05, lw=0)
        if labels:
            ax.annotate(label, (pd.Timestamp(a), 1.0), xycoords=("data", "axes fraction"),
                        xytext=(3, -3), textcoords="offset points", fontsize=11 * FS["k"],
                        color=INK2, va="top", rotation=90)


def _end_labels(ax, series: dict, fmt, min_gap: float, log: bool = False):
    """Label each line at its right end, nudging labels apart vertically."""
    ends = sorted(((float(s.iloc[-1]), n) for n, s in series.items()), reverse=True)
    pos = []
    for y, n in ends:
        yy = np.log10(y) if log else y
        if pos and pos[-1] - yy < min_gap:
            yy = pos[-1] - min_gap
        pos.append(yy)
        ax.annotate(f"{n}  {fmt(y)}", (series[n].index[-1], 10 ** yy if log else yy),
                    xytext=(8, 0), textcoords="offset points", fontsize=12 * FS["k"],
                    color=INK, va="center", annotation_clip=False)


# ---------------------------------------------------------------------------
def growth(results, names=None, fname="01_growth.png", title=None, size=(10, 5.4)):
    names = names or list(results)
    fig, ax = plt.subplots(figsize=size)
    lv = {n: results[n].level for n in names}
    for n, s in lv.items():
        ax.plot(s, label=n, **_style(n))
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_minor_formatter(mtick.NullFormatter())
    ax.set_yticks([100, 150, 200, 300, 500, 800, 1200])
    ax.set_title(title or "Growth of 100 since January 2016, net of costs (log scale)")
    _end_labels(ax, lv, lambda v: f"{v:,.0f}", 0.065, log=True)
    ax.legend(loc="upper left", fontsize=12.5 * FS["k"])
    _save(fig, fname)


def allocation(diag: pd.DataFrame):
    d = diag.loc[C.BACKTEST_START:]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    layers = [d[f"w {s}"] for s in C.SECTORS] + [d["cash"]]
    labels = list(C.SECTORS) + ["T-bills"]
    colors = [SECTOR_COLORS[s] for s in C.SECTORS] + [CASH]
    ax.stackplot(d.index, layers, labels=labels, colors=colors, edgecolor="white", lw=0.3)
    ax.set_ylim(0, 1)
    ax.margins(x=0)
    ax.yaxis.set_major_formatter(PCT0)
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_title("Weekly allocation: four sectors and T-bills")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=12.5 * FS["k"],
              frameon=False)
    _save(fig, "02_allocation.png")


def vol_control(results):
    idx = results[C.INDEX_SHORT].returns
    q = results[C.BENCHMARK_NAME].returns
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6.6), sharex=True,
                                 gridspec_kw={"height_ratios": [1, 1]})
    a1.plot(rolling_vol(q), color=GREY, lw=2.2)
    a1.set_title("Nasdaq-100: realised volatility over 3 months")
    a1.yaxis.set_major_formatter(PCT0)
    _shade(a1)
    v = rolling_vol(idx)
    a2.plot(v, color=ORANGE, lw=2.6)
    a2.axhline(C.VOL_TARGET, color=INK, lw=1.2, ls=":")
    a2.annotate("5.5% ceiling", (1.0, C.VOL_TARGET), xycoords=("axes fraction", "data"),
                xytext=(6, 0), textcoords="offset points", fontsize=12 * FS["k"], color=INK,
                va="center", annotation_clip=False)
    a2.set_ylim(0, max(0.11, v.max() * 1.1))
    a2.yaxis.set_major_formatter(PCT0)
    a2.set_title(f"{C.INDEX_SHORT}: realised volatility over 3 months")
    _shade(a2)
    _save(fig, "03_vol_control.png")


def drawdowns(results, names=None):
    names = names or [C.INDEX_SHORT, C.STATIC_NAME, C.BENCHMARK_NAME, C.BASKET_NAME]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for n in names:
        dd = drawdown_series(results[n].returns)
        ax.plot(dd, label=f"{n} (max {dd.min():.0%})", **_style(n))
    ax.yaxis.set_major_formatter(PCT0)
    ax.set_title("Drawdown from the previous peak")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=12.5 * FS["k"])
    _shade(ax)
    _save(fig, "04_drawdowns.png")


def risk_return(stats: pd.DataFrame, sectors: pd.DataFrame | None = None):
    fig, ax = plt.subplots(figsize=(9, 5.8))
    for n in stats.index:
        x, y = stats.loc[n, "Ann. volatility"], stats.loc[n, "CAGR"]
        ax.scatter(x, y, s=120 if n == C.INDEX_SHORT else 70, color=COLORS.get(n, INK2),
                   edgecolor="white", lw=2, zorder=4)
        dy = {C.INDEX_SHORT: 16, C.SINGLE_NAME: 0, C.STATIC_NAME: -16,
              C.BENCHMARK_NAME: -12}.get(n, 0)
        ax.annotate(f"{n} · Sharpe {stats.loc[n, 'Sharpe (excess of T-bill)']:.2f}", (x, y),
                    xytext=(12, dy), textcoords="offset points", fontsize=12 * FS["k"], color=INK,
                    va="center", fontweight="bold" if n == C.INDEX_SHORT else "normal")
    if sectors is not None:
        for n in C.SECTORS:
            x, y = sectors.loc[n, "Ann. volatility"], sectors.loc[n, "CAGR"]
            ax.scatter(x, y, s=55, facecolor="white", edgecolor=SECTOR_COLORS[n], lw=2, zorder=4)
            left = n.startswith("Hardware")
            ax.annotate(n, (x, y), xytext=(-9 if left else 8, 8 if left else 0),
                        textcoords="offset points", fontsize=11.5 * FS["k"], color=INK2,
                        va="center", ha="right" if left else "left")
    ax.axvline(C.VOL_TARGET, color=INK, lw=1, ls=":")
    ax.xaxis.set_major_formatter(PCT0)
    ax.yaxis.set_major_formatter(PCT0)
    ax.set_xlim(0, None)
    ax.set_ylim(0, None)
    ax.set_xlabel("Annualised volatility")
    ax.set_ylabel("Annual return (CAGR)")
    ax.set_title("Return and risk, January 2016 to today")
    _save(fig, "05_risk_return.png")


def exposure_vs_vol(diag):
    d = diag.loc[C.BACKTEST_START:]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6.6), sharex=True)
    a1.plot(d["sigma hat"], color=INK2, lw=2)
    a1.axhline(C.VOL_TARGET, color=ORANGE, lw=1.2, ls=":")
    a1.annotate("5.5%", (d.index[0], C.VOL_TARGET), xytext=(4, 4),
                textcoords="offset points", fontsize=12 * FS["k"], color=INK)
    a1.yaxis.set_major_formatter(PCT0)
    a1.set_title("Ex-ante volatility of the fully invested sector mix (max of 20 and 60 days)")
    _shade(a1)
    a2.fill_between(d.index, d["exposure"], color=ORANGE, alpha=0.18, lw=0)
    a2.plot(d["exposure"], color=ORANGE, lw=2.4)
    a2.set_ylim(0, 1)
    a2.yaxis.set_major_formatter(PCT0)
    a2.set_title("Equity exposure = 5.5% / ex-ante volatility (rest in T-bills)")
    _shade(a2)
    _save(fig, "06_exposure_vs_vol.png")


def correlation(diag):
    d = diag.loc[C.BACKTEST_START:]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 7.6), sharex=True,
                                 gridspec_kw={"hspace": 0.75})
    for s in C.SECTORS:
        a1.plot(d[f"vol {s}"], color=SECTOR_COLORS[s], lw=2, label=s)
    a1.yaxis.set_major_formatter(PCT0)
    a1.set_title("Volatility of each sector sub-index (60 days)")
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=4,
              fontsize=12 * FS["k"], frameon=False, handlelength=1.2, columnspacing=1.2)
    a2.plot(d["avg corr"], color=INK, lw=2.2)
    a2.set_ylim(0, 1)
    a2.set_title("Average correlation between the four sectors (60 days)")
    _shade(a2)
    _save(fig, "07_vol_and_correlation.png")


def calendar(cal: pd.DataFrame):
    names = [C.INDEX_SHORT, C.BENCHMARK_NAME]
    c = cal[names]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(c))
    wdt = 0.38
    for i, n in enumerate(names):
        ax.bar(x + (i - 0.5) * wdt, c[n], wdt - 0.04, color=COLORS[n], label=n,
               zorder=3)
    for i, v in enumerate(c[C.INDEX_SHORT]):
        ax.annotate(f"{v:+.0%}", (x[i] - wdt / 2, v), xytext=(0, 3 if v >= 0 else -10),
                    textcoords="offset points", ha="center", fontsize=11 * FS["k"], color=INK)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x, [str(y) if y != c.index[-1] else f"{y}\nYTD" for y in c.index])
    ax.yaxis.set_major_formatter(PCT0)
    ax.grid(axis="x", visible=False)
    ax.set_title("Calendar-year returns")
    ax.legend(loc="lower left", fontsize=12.5 * FS["k"])
    _save(fig, "08_calendar_years.png")


def relative_weights(diag):
    d = diag.loc[C.BACKTEST_START:]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.stackplot(d.index, [d[f"x {s}"] for s in C.SECTORS], labels=list(C.SECTORS),
                 colors=[SECTOR_COLORS[s] for s in C.SECTORS], edgecolor="white", lw=0.3)
    ax.axhline(0.25, color="white", lw=0.8, ls=":")
    ax.set_ylim(0, 1)
    ax.margins(x=0)
    ax.yaxis.set_major_formatter(PCT0)
    ax.set_title("Equal-risk sector mix before scaling (sums to 100%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=12.5 * FS["k"])
    _save(fig, "09_relative_weights.png")


def monthly_distribution(results):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    bins = np.arange(-0.16, 0.17, 0.01)
    for ax, n in zip(axes, [C.INDEX_SHORT, C.BENCHMARK_NAME]):
        m = monthly_returns(results[n].returns)
        ax.hist(m.clip(-0.155, 0.155), bins=bins, color=COLORS[n], edgecolor="white", lw=1.5,
                zorder=3)
        ax.xaxis.set_major_formatter(PCT0)
        ax.set_title(f"{n}: monthly returns")
        ax.annotate(f"worst {m.min():+.1%}\nbest {m.max():+.1%}", (0.03, 0.95),
                    xycoords="axes fraction", va="top", fontsize=12 * FS["k"], color=INK)
    axes[0].set_ylabel("Number of months")
    _save(fig, "10_monthly_distribution.png")


def notes_chart(notes: pd.DataFrame, notes_q: pd.DataFrame, terms: pd.DataFrame):
    """Return of each twin-win note by issue month: one panel per underlying, same scale."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, sharey=True)
    for ax, (n, nt) in zip(axes, [(C.INDEX_SHORT, notes), (C.BENCHMARK_NAME, notes_q)]):
        r = nt["Annualised return"].astype(float)
        r.index = pd.to_datetime(r.index)
        win = (nt["Payoff"].astype(float) > 1 + 1e-9).mean()
        ax.bar(r.index, r.values, width=22, color=COLORS[n], zorder=3)
        ax.set_title(f"{n}: participation {terms.loc[n, 'Participation']:.0%}, "
                     f"{win:.0%} of notes paid, average {r.mean():.1%} a year",
                     fontsize=13 * FS["k"])
        ax.yaxis.set_major_formatter(PCT0)
        ax.grid(axis="x", visible=False)
        ax.axhline(0, color=INK2, lw=0.8)
    axes[1].set_xlabel("Issue month")
    fig.supylabel("Return a year", fontsize=12.5 * FS["k"], color=INK2)
    _save(fig, "11_note_backtest.png")


def payoff_chart(terms: pd.DataFrame):
    """Twin-win payoff at maturity against the underlying's move, barriers not touched."""
    p = terms.loc[C.INDEX_SHORT, "Participation"]
    up, dn = C.NOTE_UP_BARRIER - 1, C.NOTE_DOWN_BARRIER - 1
    x = np.linspace(-0.15, 0.30, 901)
    alive = (x > dn) & (x < up)
    y = np.where(alive, 1 + p * np.abs(x), np.nan)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.axvspan(dn, up, color=ORANGE, alpha=0.07, lw=0, zorder=1)
    ax.plot(x, y, color=ORANGE, lw=3.2, zorder=5,
            label=f"Barriers never touched: 100 + {p:.0%} \u00d7 |move|")
    ax.plot(x, np.ones_like(x), color=INK2, lw=2, ls="--", zorder=4,
            label="A barrier touched: 100, the capital back")
    for b, lab in [(dn, f"put knocked out\nat {dn:.0%}"), (up, f"call knocked out\nat +{up:.0%}")]:
        ax.axvline(b, color=INK, lw=1, ls=":")
        ax.annotate(lab, (b, 1 + p * abs(b)), xytext=(6 if b > 0 else -6, 0),
                    textcoords="offset points", ha="left" if b > 0 else "right", va="center",
                    fontsize=11.5 * FS["k"], color=INK)
    ax.xaxis.set_major_formatter(PCT0)
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v * 100:.0f}"))
    ax.set_xlabel(f"Move of the index (excess return) after {C.NOTE_MATURITY} years")
    ax.set_ylabel("Repaid per 100")
    ax.set_ylim(0.9, 1 + p * up * 1.75)
    ax.set_title(f"{C.NOTE_MATURITY}-year capital-protected twin win: payoff at maturity")
    ax.legend(loc="upper left", fontsize=12 * FS["k"])
    _save(fig, "12_twin_win_payoff.png")


def episodes_chart(ep: pd.DataFrame):
    names = [C.INDEX_SHORT, C.BENCHMARK_NAME]
    e = ep.loc[names].T
    fig, ax = plt.subplots(figsize=(10, 4.8))
    y = np.arange(len(e))
    h = 0.38
    for i, n in enumerate(names):
        ax.barh(y + (i - 0.5) * h, e[n], h - 0.05, color=COLORS[n], label=n, zorder=3)
        for j, v in enumerate(e[n]):
            ax.annotate(f"{v:+.0%}", (v, y[j] + (i - 0.5) * h), xytext=(4 if v >= 0 else -4, 0),
                        textcoords="offset points", ha="left" if v >= 0 else "right",
                        va="center", fontsize=11.5 * FS["k"], color=INK)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(y, e.index)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PCT0)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(e.min().min() * 1.35, e.max().max() * 1.25)
    ax.set_title("Return during market episodes")
    ax.legend(loc="lower right", fontsize=12.5 * FS["k"])
    _save(fig, "13_episodes.png")


def hero(results):
    """Clean two-line chart for the title and pitch slides."""
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for n in [C.BENCHMARK_NAME, C.INDEX_SHORT]:
        dd = drawdown_series(results[n].returns)
        ax.fill_between(dd.index, dd, color=COLORS[n], alpha=0.35 if n == C.INDEX_SHORT else 0.25,
                        lw=0)
        ax.plot(dd, color=COLORS[n], lw=2.4 if n == C.INDEX_SHORT else 1.6,
                label=f"{n}: worst fall {dd.min():.0%}")
    ax.legend(loc="lower left", fontsize=12.5 * FS["k"])
    ax.yaxis.set_major_formatter(PCT0)
    ax.set_ylim(-0.42, 0.02)
    ax.set_title("Falls from the previous peak")
    _save(fig, "14_hero_drawdowns.png")


def sector_contrib(attrib: pd.DataFrame):
    a = attrib.drop(index="Average per year")
    cols = list(C.SECTORS) + ["T-bills"]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(a))
    pos = np.zeros(len(a))
    neg = np.zeros(len(a))
    for c in cols:
        v = a[c].to_numpy()
        base = np.where(v >= 0, pos, neg)
        ax.bar(x, v, 0.62, bottom=base, color=SECTOR_COLORS.get(c, "#AEB7C6"), label=c,
               edgecolor="white", lw=1, zorder=3)
        pos += np.where(v >= 0, v, 0)
        neg += np.where(v < 0, v, 0)
    ax.scatter(x, a["Total"], color=INK, s=22, zorder=5, label="Index return")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x, [str(y) for y in a.index])
    ax.yaxis.set_major_formatter(PCT0)
    ax.grid(axis="x", visible=False)
    ax.set_title("Contribution to return: sectors and T-bills")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=12.5 * FS["k"],
              frameon=False)
    _save(fig, "15_contribution.png")


def make_all(*args, **kwargs):
    """Full-size charts, then compact copies (*_c.png, larger text) for small slots."""
    for k, sfx in [(1.0, ""), (1.45, "_c")]:
        set_scale(k, sfx)
        _make_all(*args, **kwargs)
    set_scale(1.0)


def _make_all(results, diag, sec_r, rf, notes, notes_q, terms, stats=None, sectors=None,
              cal=None, ep=None, attrib=None, sens=None, rate=None):
    from . import metrics as M, product as PR
    stats = stats if stats is not None else M.summary(results, rf)
    growth(results)
    growth(results, [C.INDEX_SHORT, C.BENCHMARK_NAME], "01b_growth_index_vs_nasdaq.png",
           "Growth of 100 since January 2016 (log scale)", size=(10, 4.8))
    allocation(diag)
    vol_control(results)
    drawdowns(results)
    risk_return(stats, sectors)
    exposure_vs_vol(diag)
    correlation(diag)
    calendar(cal if cal is not None else M.calendar_returns(results))
    relative_weights(diag)
    monthly_distribution(results)
    notes_chart(notes, notes_q, terms)
    payoff_chart(terms)
    episodes_chart(ep if ep is not None else M.episode_returns(results))
    hero(results)
    sector_contrib(attrib if attrib is not None else M.attribution(results[C.INDEX_SHORT], sec_r, rf))
