#!/usr/bin/env python3
"""Real-world regime benchmark: four empirically calibrated contemporary systems
vs. the two reference designs, under three AI-automation shocks.

Empirical anchors calibrated from OECD, World Bank, IMF, SWFI, and WID data.
All four real-world regimes have has_csef == False: no constitutional per-citizen
UBC equity fund (equity_cap = csef_draw_rate = estate_diffusion_rate = 0).

Run with the project venv:  .venv/bin/python real_world_benchmark.py
Writes results/real_world_benchmark.csv and charts/real_world_benchmark.png.
"""
from __future__ import annotations

from dataclasses import replace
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
SHOCKS = {0.50: "Mild", 0.65: "Severe", 0.75: "Transformative"}
TRANSFORMATIVE = 0.75

# Exact overrides from the calibration memo (§3), with the three CSEF knobs held
# at zero so has_csef is False. tau_land = 0.177 = 2.66% GDP / 0.15 land-rent
# base; Singapore uses the effective cash tax wedge (CPF is forced saving).
REAL_WORLD = {
    "us_mixed": dict(
        tau_labor=0.30, tau_cap=0.22, tau_land=0.177, investment_share=0.216,
        housing_supply_elasticity=1.80, nordic_displacement_benefit=0.20,
        capital_flight_rate=0.05, commons_share=0.15,
        equity_cap=0.0, csef_draw_rate=0.0, estate_diffusion_rate=0.0,
    ),
    "eu_continental": dict(
        tau_labor=0.47, tau_cap=0.25, tau_land=0.08, investment_share=0.223,
        housing_supply_elasticity=0.40, nordic_displacement_benefit=0.29,
        capital_flight_rate=0.05, commons_share=0.30,
        equity_cap=0.0, csef_draw_rate=0.0, estate_diffusion_rate=0.0,
    ),
    "singapore_hybrid": dict(
        tau_labor=0.22, tau_cap=0.17, tau_land=0.0, investment_share=0.211,
        housing_supply_elasticity=1.30, nordic_displacement_benefit=0.10,
        capital_flight_rate=0.01, commons_share=0.25,
        equity_cap=0.0, csef_draw_rate=0.0, estate_diffusion_rate=0.0,
    ),
    "china_state_cap": dict(
        tau_labor=0.31, tau_cap=0.25, tau_land=0.0, investment_share=0.411,
        housing_supply_elasticity=1.00, nordic_displacement_benefit=0.07,
        capital_flight_rate=0.01, commons_share=0.25,
        equity_cap=0.0, csef_draw_rate=0.0, estate_diffusion_rate=0.0,
    ),
}
REFERENCE = tuple(k for k in REGIMES if k != "pure_capitalism")
ORDER = [*REAL_WORLD, *REFERENCE]
SOVEREIGN = "sovereign_equity_v02"

LABELS = {
    "us_mixed": "US Mixed Capitalism",
    "eu_continental": "EU Continental",
    "singapore_hybrid": "Singapore Hybrid",
    "china_state_cap": "China State Capital",
    "nordic_social_democracy": "Nordic Social Democracy",
    "sovereign_equity_v02": "Sovereign Equity",
}
SHORT = {
    "us_mixed": "US\nMixed",
    "eu_continental": "EU\nContinental",
    "singapore_hybrid": "Singapore\nHybrid",
    "china_state_cap": "China\nState Cap.",
    "nordic_social_democracy": "Nordic\nSoc. Dem.",
    "sovereign_equity_v02": "Sovereign\nEquity",
}

# Okabe-Ito colorblind-safe palette.
BLUE, VERM, GREEN, ORANGE = "#0072B2", "#D55E00", "#009E73", "#E69F00"
SKY, PURPLE, GREY = "#56B4E9", "#CC79A7", "#888888"
COLORS = {
    "us_mixed": VERM, "eu_continental": BLUE, "singapore_hybrid": ORANGE,
    "china_state_cap": PURPLE, "nordic_social_democracy": SKY,
    SOVEREIGN: GREEN,
}
SHOCK_COLORS = {0.50: "#BFD3E6", 0.65: "#6BAED6", 0.75: "#08519C"}

METRICS = [
    "income_gini", "wealth_gini", "median_real_income", "top10_after_tax_income",
    "fiscal_balance_pct_gdp", "gdp_potential", "gdp_realized",
    "demand_utilization", "tfp", "csef_to_gdp", "ubc_dividend_per_capita",
    "cost_of_living_index",
]
CSV_COLS = ["label", "regime", "scenario", "gamma_end", "year", *METRICS]

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.facecolor": "white", "font.family": "DejaVu Sans", "font.size": 10,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "figure.titlesize": 13, "figure.titleweight": "bold",
    "axes.grid": True, "grid.color": "#E3E7EB", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
})


# --------------------------------------------------------------------------- #
# Simulation
# --------------------------------------------------------------------------- #
def build_records() -> pd.DataFrame:
    """18 Year-29 rows: 6 regimes x 3 shocks."""
    for key, overrides in REAL_WORLD.items():
        # has_csef is a derived property, not an overridable field: force it via
        # the three knobs that define it, and verify against model.REGIMES.
        cfg = replace(REGIMES["pure_capitalism"], **overrides)
        assert not cfg.has_csef, f"{key} unexpectedly has a CSEF"

    rows: list[dict] = []
    for gamma, shock in SHOCKS.items():
        for key in ORDER:
            is_real = key in REAL_WORLD
            base = "pure_capitalism" if is_real else key
            overrides = REAL_WORLD[key] if is_real else None
            out = run_simulation(base, gamma_end=gamma, overrides=overrides, **BASE)
            last = out.loc[pd.to_numeric(out["year"]).idxmax()]
            assert int(last["year"]) == 29, "expected a Year-29 terminal row"
            row = {
                "label": LABELS[key], "regime": key, "scenario": shock,
                "gamma_end": gamma, "year": 29,
            }
            row.update({c: float(last[c]) for c in METRICS})
            rows.append(row)

    df = pd.DataFrame(rows, columns=CSV_COLS)
    assert len(df) == 18 and df["year"].eq(29).all()
    assert np.isfinite(df[METRICS].to_numpy()).all(), "non-finite metric"
    return df.round(6)


# --------------------------------------------------------------------------- #
# Plot helpers
# --------------------------------------------------------------------------- #
def _panel(ax, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_title(title, loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.tick_params(length=0)


def _highlight_label(ax, *, axis: str = "x") -> None:
    ticks = ax.get_xticklabels() if axis == "x" else ax.get_yticklabels()
    for tick in ticks:
        if SOVEREIGN in tick.get_text().replace("\n", " "):
            tick.set_fontweight("bold")
            tick.set_color(GREEN)


def _value(ax, x, y, text, *, color="#222222", dy=3, ha="center", size=6.2,
           box=False) -> None:
    kw = dict(color=color, fontsize=size, ha=ha, va="bottom", zorder=8)
    if box:
        kw.update(bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=color,
                            alpha=0.85, lw=0.6))
    ax.annotate(text, (x, y), xytext=(0, dy), textcoords="offset points", **kw)


def _at(df: pd.DataFrame, regime: str, gamma: float, column: str) -> float:
    sub = df.loc[(df["regime"] == regime) & np.isclose(df["gamma_end"], gamma)]
    assert len(sub) == 1, f"missing row for {regime} / {gamma}"
    return float(sub[column].iloc[0])


def make_dashboard(df: pd.DataFrame, path: Path) -> Path:
    t = df.loc[np.isclose(df["gamma_end"], TRANSFORMATIVE)]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    x = np.arange(len(ORDER))

    # Panel 1 -- wealth Gini vs income Gini (transformative, Year 29).
    ax = axes[0, 0]
    offsets = {
        "us_mixed": (-10, 10, "right"), "eu_continental": (10, -14, "left"),
        "singapore_hybrid": (-10, 10, "right"), "china_state_cap": (-10, 8, "right"),
        "nordic_social_democracy": (10, -14, "left"), SOVEREIGN: (-10, 10, "right"),
    }
    for key in ORDER:
        ig = _at(df, key, TRANSFORMATIVE, "income_gini")
        wg = _at(df, key, TRANSFORMATIVE, "wealth_gini")
        hi = key == SOVEREIGN
        ax.scatter(ig, wg, s=220 if hi else 110, color=COLORS[key],
                   marker="*" if hi else "o", edgecolors="black" if hi else "white",
                   linewidths=0.9, zorder=5 if hi else 4)
        dx, dy, ha = offsets[key]
        ax.annotate(LABELS[key], (ig, wg), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, fontsize=7.8, fontweight="bold" if hi else "normal",
                    color=GREEN if hi else "#333333",
                    bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=COLORS[key],
                              alpha=0.9, lw=0.6))
    ax.plot([0.32, 0.86], [0.32, 0.86], ls=":", color=GREY, lw=1.0, zorder=1)
    ax.text(0.56, 0.59, "45°: wealth = income Gini", color=GREY, fontsize=7.5,
            rotation=28, va="bottom")
    ax.set_xlim(0.35, 0.80)
    ax.set_ylim(0.50, 0.87)
    _panel(ax, "1 · Wealth Inequality vs. Income Inequality",
           "Income Gini (after tax/transfer)", "Wealth Gini")

    # Panel 2 -- median income and top-10% upside, each scaled to its own max.
    ax = axes[0, 1]
    bars_spec = [
        ("median_real_income", "Median real income", BLUE, "{:,.1f}"),
        ("top10_after_tax_income", "Top-10% builder upside", VERM, "{:,.0f}"),
    ]
    h = 0.37
    se_pos = ORDER.index(SOVEREIGN)
    ax.axhspan(se_pos - 0.46, se_pos + 0.46, color=GREEN, alpha=0.07, zorder=0)
    for i, (col, name, color, fmt) in enumerate(bars_spec):
        vals = t[col].to_numpy(dtype=float)
        norm = vals / vals.max()
        bars = ax.barh(x + (i - 0.5) * h, norm, h, color=color, label=name,
                       edgecolor="white", linewidth=0.6, zorder=3)
        for bar, v, nv in zip(bars, vals, norm):
            ax.text(nv + 0.012, bar.get_y() + bar.get_height() / 2,
                    fmt.format(v), va="center", ha="left", fontsize=6.6,
                    color="#333333", zorder=8)
    ax.set_yticks(x, [LABELS[k] for k in ORDER])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.20)
    ax.set_xticks([0, 0.5, 1.0], ["0", "50%", "max"])
    _highlight_label(ax, axis="y")
    _panel(ax, "2 · Median Real Income & Top-10% Builder Upside",
           "Scaled to each metric's own maximum (labels = raw model units)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    # Panel 3 -- fiscal balance across all three shocks.
    ax = axes[1, 0]
    w = 0.26
    for i, (gamma, shock) in enumerate(SHOCKS.items()):
        vals = [_at(df, key, gamma, "fiscal_balance_pct_gdp") for key in ORDER]
        bars = ax.bar(x + (i - 1) * w, vals, w, color=SHOCK_COLORS[gamma],
                      edgecolor="white", linewidth=0.6,
                      label=f"{shock} (γ = {gamma:.2f})", zorder=3)
        for bar, v in zip(bars, vals):
            _value(ax, bar.get_x() + bar.get_width() / 2, bar.get_height(),
                   f"{v:+.1f}", dy=2 if v >= 0 else -9, size=6.0)
    ax.axhline(0, color="#555555", lw=0.9, ls=":")
    ax.set_xticks(x, [SHORT[k] for k in ORDER])
    _highlight_label(ax, axis="x")
    ax.set_ylim(min(-50, df["fiscal_balance_pct_gdp"].min() - 6), 6)
    _panel(ax, "3 · Fiscal Balance Across AI Shocks", "Regime", "% of GDP")
    ax.legend(loc="lower left", frameon=True, framealpha=0.9, ncol=3)

    # Panel 4 -- realized GDP (bars) and demand utilization (right-axis markers).
    ax = axes[1, 1]
    gdp = t["gdp_realized"].to_numpy(dtype=float)
    du = t["demand_utilization"].to_numpy(dtype=float)
    for i, key in enumerate(ORDER):
        hi = key == SOVEREIGN
        ax.bar(i, gdp[i], color=COLORS[key], width=0.66,
               edgecolor="black" if hi else "white", linewidth=1.6 if hi else 0.6,
               hatch="///" if hi else "", zorder=3)
        # Tall bars take an inside label so they cannot collide with the
        # demand-utilization markers on the right axis.
        if gdp[i] > 25:
            ax.text(i, gdp[i] - 4, f"{gdp[i]:,.1f}", ha="center", va="top",
                    fontsize=7.6, color="white", fontweight="bold", zorder=8)
        else:
            _value(ax, i, gdp[i], f"{gdp[i]:,.1f}", size=7.0, box=hi)
    ax.set_xticks(x, [SHORT[k] for k in ORDER])
    _highlight_label(ax, axis="x")
    ax.set_ylim(0, gdp.max() * 1.18)
    _panel(ax, "4 · Realized GDP & Demand Utilization", "Regime", "Realized GDP")
    ax2 = ax.twinx()
    ax2.plot(x, du, marker="D", ls="none", color="#222222", ms=7,
             markeredgecolor="white", markeredgewidth=0.7, zorder=6,
             label="Demand utilization (right)")
    for i, v in enumerate(du):
        ax2.annotate(f"{v:.2f}", (i, v), xytext=(0, 7), textcoords="offset points",
                     ha="center", fontsize=6.8, color="#222222", zorder=8)
    ax2.set_ylim(0, 1.18)
    ax2.set_ylabel("Demand utilization", color="#222222")
    ax2.tick_params(axis="y", colors="#222222")
    ax2.grid(False)
    handles = [
        Line2D([0], [0], color=COLORS[k], lw=8,
               label=f"{LABELS[k]}{'  ★' if k == SOVEREIGN else ''}")
        for k in ORDER
    ] + [Line2D([0], [0], color="#222222", marker="D", ls="none", ms=6,
                label="Demand utilization (right)")]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False,
               bbox_to_anchor=(0.5, 0.012), fontsize=7.8)

    fig.suptitle("Real-World Regime Benchmark: Year 30 Under Transformative AI (75% Automation Weight)")
    fig.text(0.5, 0.045,
             "Four empirically calibrated economies vs. two reference models · Year 30 · "
             "2,000 households · hatched bar / ★ = Sovereign Equity",
             ha="center", fontsize=8.3, color="#555555")
    fig.tight_layout(rect=[0, 0.085, 1, 0.94])
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def print_table(df: pd.DataFrame) -> None:
    t = df.loc[np.isclose(df["gamma_end"], TRANSFORMATIVE)]
    t = t.set_index("regime").loc[ORDER].reset_index()
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
    print(f"\n=== Year-29 Transformative AI (gamma_end = {TRANSFORMATIVE}) — all 6 regimes ===")
    print(t[["label", "scenario", *METRICS]].to_string(index=False))
    print()


def main() -> None:
    df = build_records()
    RESULTS.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS / "real_world_benchmark.csv"
    df.to_csv(csv_path, index=False)
    chart_path = make_dashboard(df, CHARTS / "real_world_benchmark.png")
    print(f"Wrote {len(df)} Year-29 rows -> {csv_path}")
    print(f"Wrote dashboard -> {chart_path}")
    print_table(df)


if __name__ == "__main__":
    main()
