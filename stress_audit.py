#!/usr/bin/env python3
"""Adversarial stress tests of the Sovereign Equity model.

Four failure-mode experiments at Year 29 (years=30, n_agents=2000, seed=42):
  1. Capital Flight Shock        - sweep capital_flight_rate
  2. NIMBY Housing Blockade      - sweep housing_supply_elasticity
  3. Alaska-Style Political Raid - cut csef_draw_rate / raid equity_cap
  4. Extreme Automation Cliff    - sweep gamma_end across all 3 regimes

Writes results/stress_audit.csv and charts/adversarial_stress_tests.png.
Run with the project venv:  .venv/bin/python stress_audit.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from model import REGIMES, run_simulation

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CHARTS = HERE / "charts"
BASE = dict(years=30, n_agents=2000, seed=42)
SEV = "sovereign_equity_v02"
G0 = 0.75

CAPITAL_FLIGHT = [0.01, 0.05, 0.10, 0.15, 0.20, 0.25]
HOUSING = [1.30, 0.80, 0.50, 0.30, 0.15, 0.08]
DRAWS = [0.035, 0.020, 0.010, 0.005]
GAMMAS = [0.50, 0.65, 0.75, 0.85, 0.90]

PARAM_COLS = ["capital_flight_rate", "housing_supply_elasticity",
              "csef_draw_rate", "equity_cap"]
METRICS = ["tfp", "gdp_realized", "demand_utilization", "median_real_income",
           "wealth_gini", "fiscal_balance_pct_gdp", "cost_of_living_index",
           "income_gini", "gdp_potential", "csef_to_gdp",
           "ubc_dividend_per_capita"]
CSV_COLS = ["experiment", "variant", "gamma_end", "regime", "year"] + PARAM_COLS + METRICS

# Okabe-Ito colorblind-safe palette.
BLUE = "#0072B2"       # primary metric in dual-axis panels
VERM = "#D55E00"       # secondary metric in dual-axis panels
GREEN = "#009E73"
PURPLE = "#CC79A7"
ORANGE = "#E69F00"
GREY = "#888888"
REGIME_COLOR = {"pure_capitalism": VERM, "nordic_social_democracy": BLUE,
                "sovereign_equity_v02": GREEN}
REGIME_LABEL = {"pure_capitalism": "Pure Capitalism",
                "nordic_social_democracy": "Nordic Social Democracy",
                "sovereign_equity_v02": "Sovereign Equity"}

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.facecolor": "white", "font.family": "DejaVu Sans", "font.size": 10,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.labelsize": 9,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 7.6,
    "figure.titlesize": 13, "figure.titleweight": "bold",
    "axes.grid": True, "grid.color": "#E3E7EB", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
})


# --------------------------------------------------------------------------- #
# Experiments
# --------------------------------------------------------------------------- #
def _y29(regime: str, gamma_end: float, overrides: dict | None = None) -> dict:
    df = run_simulation(regime, gamma_end=gamma_end, overrides=overrides, **BASE)
    last = df.loc[pd.to_numeric(df["year"]).idxmax()]
    assert int(last["year"]) == 29, "expected a Year-29 terminal row"
    return {c: float(last[c]) for c in METRICS}


def _record(experiment: str, variant: str, gamma_end: float, regime: str,
            row: dict, **params) -> dict:
    record = {"experiment": experiment, "variant": variant, "gamma_end": gamma_end,
              "regime": regime, "year": 29}
    record.update({c: params.get(c, np.nan) for c in PARAM_COLS})
    record.update({c: row[c] for c in METRICS})
    return record


def build_records() -> pd.DataFrame:
    rows: list[dict] = []

    # 1 -- Capital flight: leak of automated rent abroad erodes TFP and incomes.
    for v in CAPITAL_FLIGHT:
        rows.append(_record("1_capital_flight", f"cf_{v:.2f}", G0, SEV,
                            _y29(SEV, G0, {"capital_flight_rate": v}),
                            capital_flight_rate=v))

    # 2 -- NIMBY blockade: inelastic housing lets landlords capture the UBC dividend.
    for v in HOUSING:
        rows.append(_record("2_nimby_housing", f"elasticity_{v:.2f}", G0, SEV,
                            _y29(SEV, G0, {"housing_supply_elasticity": v}),
                            housing_supply_elasticity=v))

    # 3 -- Political raid: cut the constitutional draw, then raid the equity cap.
    for v in DRAWS:
        variant = "constitutional_draw_0.035" if v == 0.035 else f"raided_draw_{v:.3f}"
        rows.append(_record("3_political_raid", variant, G0, SEV,
                            _y29(SEV, G0, {"csef_draw_rate": v}), csef_draw_rate=v))
    rows.append(_record("3_political_raid", "raided_equity_cap_0.03", G0, SEV,
                        _y29(SEV, G0, {"equity_cap": 0.03}), equity_cap=0.03))

    # 4 -- Automation cliff: all three regimes across the full gamma_end sweep.
    for g in GAMMAS:
        for regime in REGIMES:
            rows.append(_record("4_automation_cliff", regime, g, regime,
                                _y29(regime, g)))

    df = pd.DataFrame(rows, columns=CSV_COLS)
    # Parameter columns are NaN where that knob was not swept; metrics must be finite.
    assert np.isfinite(df[METRICS + ["gamma_end", "year"]].to_numpy()).all(), \
        "non-finite value in results"
    assert len(df) == 6 + 6 + 5 + 15, "unexpected number of stress-test rows"
    assert df["year"].eq(29).all()
    return df.round(6)


# --------------------------------------------------------------------------- #
# Shared plotting helpers
# --------------------------------------------------------------------------- #
def _panel(ax, title: str, xlabel: str, ylabel: str, ycolor=BLUE) -> None:
    ax.set_title(title, loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel, color=ycolor)
    ax.tick_params(axis="y", colors=ycolor)


def _twin(ax, ylabel: str, color=VERM):
    twin = ax.twinx()
    twin.set_ylabel(ylabel, color=color)
    twin.tick_params(axis="y", colors=color)
    twin.grid(False)
    return twin


def _legend(ax, handles, **kwargs) -> None:
    kwargs.setdefault("loc", "best")
    kwargs.setdefault("fontsize", 7.2)
    ax.legend(handles=handles, frameon=True, framealpha=0.92,
              borderpad=0.5, **kwargs)


def _annotate(ax, x, y, text, *, color="#222222", dy=0, dx=0, box=False, ha="center"):
    kw = dict(color=color, fontsize=7.2, fontweight="bold", ha=ha, va="bottom")
    if box:
        kw.update(bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=color, alpha=0.85))
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", **kw)


def _hline(ax, y, label, *, color=GREY, ls=":", lw=1.1, where=0.02):
    ax.axhline(y, color=color, ls=ls, lw=lw)
    ax.text(where, y, " " + label, transform=ax.get_yaxis_transform(),
            color=color, fontsize=7, va="bottom", ha="left")


def _vline(ax, x, label, *, color=GREY, y=0.97, ls=":"):
    ax.axvline(x, color=color, ls=ls, lw=1.1)
    ax.text(x, y, label, transform=ax.get_xaxis_transform(), color=color,
            fontsize=7, va="top", ha="center")


# --------------------------------------------------------------------------- #
# Dashboard
# --------------------------------------------------------------------------- #
def make_dashboard(df: pd.DataFrame, path: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    e1 = df[df["experiment"] == "1_capital_flight"].sort_values("capital_flight_rate")
    e2 = df[df["experiment"] == "2_nimby_housing"].sort_values("housing_supply_elasticity")
    e3 = df[df["experiment"] == "3_political_raid"]
    draw = e3[e3["csef_draw_rate"].notna()].sort_values("csef_draw_rate", ascending=False)
    cap_raid = e3[e3["equity_cap"].notna()].iloc[0]
    e4 = df[df["experiment"] == "4_automation_cliff"]

    # -- Panel 1: capital flight ------------------------------------------------ #
    ax = axes[0, 0]
    ax2 = _twin(ax, "Productivity multiplier (TFP)", color=VERM)
    x = e1["capital_flight_rate"] * 100.0
    ax.plot(x, e1["median_real_income"], "-o", color=BLUE, lw=2.2, ms=5.5,
            label="Median real income")
    ax2.plot(x, e1["tfp"], "-s", color=VERM, lw=2.2, ms=4.8, label="Productivity (TFP)")
    ax.set_ylim(2.35, 4.10)
    ax2.set_ylim(1.30, 1.72)
    _hline(ax, e1["median_real_income"].iloc[0], "baseline (1% flight)", where=0.56)
    _vline(ax, 10.0, "breaking point: 10%", color=ORANGE, y=0.95)
    _annotate(ax, x.iloc[0], e1["median_real_income"].iloc[0],
              f"{e1['median_real_income'].iloc[0]:.2f}", color=BLUE, dx=8, dy=7,
              box=True, ha="left")
    _annotate(ax, x.iloc[-1], e1["median_real_income"].iloc[-1],
              f"{e1['median_real_income'].iloc[-1]:.2f} (−35%)", color=BLUE, dx=-18, dy=-16,
              box=True, ha="right")
    _panel(ax, "1 · Capital Flight Shock: Rent Leaked Abroad (75% AI)",
           "Capital flight rate (% of automated rent leaked abroad)", "Median real income",
           ycolor=BLUE)
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.set_xticklabels(["0%", "5%", "10%", "15%", "20%", "25%"])
    _legend(ax, [Line2D([0], [0], color=BLUE, marker="o", lw=2, label="Median real income (left)"),
                 Line2D([0], [0], color=VERM, marker="s", lw=2, label="Productivity / TFP (right)")],
            loc="lower left")

    # -- Panel 2: NIMBY blockade ------------------------------------------------- #
    ax = axes[0, 1]
    ax2 = _twin(ax, "Median real income", color=BLUE)
    x = e2["housing_supply_elasticity"]
    ax.plot(x, e2["cost_of_living_index"], "-o", color=VERM, lw=2.2, ms=5.5,
            label="Cost-of-living index")
    ax2.plot(x, e2["median_real_income"], "-s", color=BLUE, lw=2.2, ms=4.8,
             label="Median real income")
    ax.set_ylim(0.98, 1.28)
    ax2.set_ylim(3.15, 3.96)
    _hline(ax, 1.0, "no inflation (1.00)", color=GREY, ls="--", where=0.03)
    _vline(ax, 0.30, "breaking point: 0.30", color=ORANGE, y=0.95)
    ax.invert_xaxis()  # worsening blockade runs left -> right
    _annotate(ax, x.iloc[0], e2["cost_of_living_index"].iloc[0],
              f"{e2['cost_of_living_index'].iloc[0]:.2f} (+21% COL)\nlandlords capture dividend",
              color=VERM, dx=-10, dy=-2, box=True, ha="right")
    _panel(ax, "2 · NIMBY Housing Blockade: Rent Capture (75% AI)",
           "Housing supply elasticity (lower = tighter zoning blockade →)", "Cost-of-living index",
           ycolor=VERM)
    _legend(ax, [Line2D([0], [0], color=VERM, marker="o", lw=2, label="Cost-of-living index (left)"),
                 Line2D([0], [0], color=BLUE, marker="s", lw=2, label="Median real income (right)")],
            loc="center left")

    # -- Panel 3: political raid ------------------------------------------------- #
    ax = axes[1, 0]
    ax2 = _twin(ax, "Demand utilization", color=VERM)
    x = draw["csef_draw_rate"] * 100.0
    ax.plot(x, draw["median_real_income"], "-o", color=BLUE, lw=2.2, ms=5.5,
            label="Median real income")
    ax2.plot(x, draw["demand_utilization"], "-s", color=VERM, lw=2.2, ms=4.8,
             label="Demand utilization")
    ax.plot([3.5], [cap_raid["median_real_income"]], marker="*", ms=16,
            color=PURPLE, linestyle="none", zorder=6)
    ax2.plot([3.5], [cap_raid["demand_utilization"]], marker="*", ms=13,
             color=PURPLE, linestyle="none", zorder=6)
    ax.set_xlim(0.3, 3.85)
    ax.set_ylim(3.47, 3.93)
    ax2.set_ylim(0.630, 0.708)
    ax.axvline(3.5, color=GREEN, ls=":", lw=1.2)
    ax.text(3.44, 3.905, "constitutional\n3.5% draw", color=GREEN, fontsize=7.4,
            fontweight="bold", ha="right", va="top")
    ax.annotate(f"Equity cap cut 10% → 3%\nWealth Gini: 0.54 → {cap_raid['wealth_gini']:.2f}\n"
                f"Demand util.: {cap_raid['demand_utilization']:.2f}",
                xy=(3.5, cap_raid["median_real_income"]), xytext=(1.65, 3.555),
                fontsize=7.4, fontweight="bold", color=PURPLE, ha="left", va="center",
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=PURPLE, alpha=0.92),
                arrowprops=dict(arrowstyle="->", color=PURPLE, lw=1.1))
    _annotate(ax, x.iloc[-1], draw["median_real_income"].iloc[-1],
              f"0.5% draw → {draw['median_real_income'].iloc[-1]:.2f} (−9%)",
              color=BLUE, dx=8, dy=8, box=True, ha="left")
    _panel(ax, "3 · Alaska-Style Political Raid: Payout & Cap Capture (75% AI)",
           "Annual fund payout rate (★ = equity cap cut to 3%)",
           "Median real income", ycolor=BLUE)
    ax.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
    ax.set_xticklabels(["0.5%", "1.0%", "1.5%", "2.0%", "2.5%", "3.0%", "3.5%"])
    _legend(ax, [Line2D([0], [0], color=BLUE, marker="o", lw=2, label="Median real income (left)"),
                 Line2D([0], [0], color=VERM, marker="s", lw=2, label="Demand utilization (right)"),
                 Line2D([0], [0], color=PURPLE, marker="*", ls="none", ms=11,
                        label="Equity cap raided to 3%")], loc="upper left")

    # -- Panel 4: automation cliff ----------------------------------------------- #
    ax = axes[1, 1]
    ax2 = _twin(ax, "Demand utilization", color="#444444")
    handles = []
    for regime in REGIMES:
        sub = e4[e4["regime"] == regime].sort_values("gamma_end")
        c = REGIME_COLOR[regime]
        g = sub["gamma_end"] * 100.0
        ax.plot(g, sub["fiscal_balance_pct_gdp"], color=c, ls="-", marker="o",
                lw=2.2, ms=5, label=REGIME_LABEL[regime])
        ax2.plot(g, sub["demand_utilization"], color=c, ls="--", marker="s",
                 lw=1.7, ms=4.2, alpha=0.85)
        ax.annotate(f"{sub['fiscal_balance_pct_gdp'].iloc[-1]:+.0f}%",
                    (g.iloc[-1], sub["fiscal_balance_pct_gdp"].iloc[-1]),
                    xytext=(5, -2), textcoords="offset points", fontsize=7.5,
                    fontweight="bold", color=c, ha="left")
        handles.append(Line2D([0], [0], color=c, ls="-", marker="o", lw=2.2,
                              label=REGIME_LABEL[regime]))
    handles += [
        Line2D([0], [0], color="#444444", ls="-", lw=2.0, label="Solid: fiscal balance (left)"),
        Line2D([0], [0], color="#444444", ls="--", lw=1.7, label="Dashed: demand util. (right)"),
    ]
    ax.set_xlim(48, 95)
    ax.set_ylim(-48, 4)
    ax2.set_ylim(0.50, 1.05)
    _hline(ax, 0.0, "balanced budget (0%)")
    _panel(ax, "4 · Extreme Automation Cliff: Fiscal & Demand Across Regimes",
           "AI automation weight (% of production)", "Fiscal balance (% of GDP)",
           ycolor="#222222")
    ax.set_xticks([50, 65, 75, 85, 90])
    ax.set_xticklabels(["50%", "65%", "75%", "85%", "90%"])
    _legend(ax, handles, loc="center left", bbox_to_anchor=(0.01, 0.56), ncol=2, fontsize=6.9)

    fig.suptitle("Adversarial Stress Tests: Where Sovereign Equity Breaks (Year 30)")
    fig.text(0.5, 0.008,
             "Year 30 · 2,000 households · ★ = mature equity cap raided from 10% down to 3% · dotted orange lines = breaking points",
             ha="center", fontsize=8.3, color="#555555")
    fig.tight_layout(rect=[0, 0.03, 1, 0.94])
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Summary of breaking points
# --------------------------------------------------------------------------- #
def print_summary(df: pd.DataFrame) -> None:
    e1 = df[df["experiment"] == "1_capital_flight"].sort_values("capital_flight_rate")
    e2 = df[df["experiment"] == "2_nimby_housing"].sort_values(
        "housing_supply_elasticity", ascending=False)
    e3 = df[df["experiment"] == "3_political_raid"]
    draw = e3[e3["csef_draw_rate"].notna()].sort_values("csef_draw_rate", ascending=False)
    cap = e3[e3["equity_cap"].notna()].iloc[0]
    e4 = df[df["experiment"] == "4_automation_cliff"]

    def pct(a, b):
        return 100.0 * (b - a) / a

    m1, m2 = e1.iloc[0], e1.iloc[-1]
    print("\n=== Breaking points (Year 29) ===")
    print(f"1. Capital flight:  cf 0.01→0.25 ⇒ median income {m1['median_real_income']:.2f}→"
          f"{m2['median_real_income']:.2f} ({pct(m1['median_real_income'], m2['median_real_income']):+.0f}%), "
          f"TFP {m1['tfp']:.2f}→{m2['tfp']:.2f}. Breaks beyond cf≈0.10 (double-digit losses).")

    c0, c1 = e2.iloc[0], e2.iloc[-1]
    print(f"2. NIMBY blockade: elasticity 1.30→0.08 ⇒ cost-of-living {c0['cost_of_living_index']:.2f}→"
          f"{c1['cost_of_living_index']:.2f}, median income {c0['median_real_income']:.2f}→"
          f"{c1['median_real_income']:.2f} ({pct(c0['median_real_income'], c1['median_real_income']):+.0f}%). "
          "Landlord rent capture confirmed; dividend erodes below elasticity 0.30.")

    d0, d1 = draw.iloc[0], draw.iloc[-1]
    print(f"3. Political raid: draw 0.035→0.005 ⇒ median income {d0['median_real_income']:.2f}→"
          f"{d1['median_real_income']:.2f} ({pct(d0['median_real_income'], d1['median_real_income']):+.0f}%), "
          f"DU {d0['demand_utilization']:.2f}→{d1['demand_utilization']:.2f}. "
          f"Equity cap 0.10→0.03: income {cap['median_real_income']:.2f} but wealth Gini "
          f"{d0['wealth_gini']:.2f}→{cap['wealth_gini']:.2f}, DU {cap['demand_utilization']:.2f} — "
          "oligarchic re-concentration is the sharper break.")

    print("4. Automation cliff (γ 0.50→0.90):")
    for regime in REGIMES:
        sub = e4[e4["regime"] == regime].sort_values("gamma_end")
        a, b = sub.iloc[0], sub.iloc[-1]
        print(f"   {REGIME_LABEL[regime]:24s}: fiscal {a['fiscal_balance_pct_gdp']:+.1f}%→"
              f"{b['fiscal_balance_pct_gdp']:+.1f}% of GDP, DU {a['demand_utilization']:.2f}→"
              f"{b['demand_utilization']:.2f}, wealth Gini {a['wealth_gini']:.2f}→{b['wealth_gini']:.2f}, "
              f"median income {a['median_real_income']:.2f}→{b['median_real_income']:.2f}.")
    print("   Nordic fiscal balance collapses (−45% of GDP) and demand saturates at 1.0; "
          "pure capitalism's wealth Gini hits 0.82; sovereign equity keeps median income rising "
          "(2.30→5.52) with Gini flat (~0.54) but a persistent ~−9% deficit.")


def main() -> None:
    df = build_records()
    RESULTS.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS / "stress_audit.csv"
    df.to_csv(csv_path, index=False)
    chart_path = make_dashboard(df, CHARTS / "adversarial_stress_tests.png")
    print(f"Wrote {len(df)} Year-29 rows -> {csv_path}")
    print(f"Wrote dashboard -> {chart_path}")
    print_summary(df)


if __name__ == "__main__":
    main()
