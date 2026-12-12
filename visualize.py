#!/usr/bin/env python3
"""Publication-grade charts for the sovereign-equity simulation.

Usage:
    .venv/bin/python visualize.py                       # 3 charts + sensitivity if model.py is importable
    .venv/bin/python visualize.py --sensitivity        # require the sensitivity sweep
    .venv/bin/python visualize.py --no-sensitivity     # 3 charts only
    .venv/bin/python visualize.py --csv PATH --outdir DIR
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
DEFAULT_CSV = HERE / "results" / "timeseries.csv"
DEFAULT_OUTDIR = HERE / "charts"

# Okabe-Ito colorblind-safe palette; regimes also differ by line style.
REGIMES = ("pure_capitalism", "nordic_social_democracy", "sovereign_equity_v02")
LABELS = {
    "pure_capitalism": "Pure Capitalism",
    "nordic_social_democracy": "Nordic Social Democracy",
    "sovereign_equity_v02": "Sovereign Equity",
}
COLORS = {
    "pure_capitalism": "#D55E00",       # vermillion
    "nordic_social_democracy": "#0072B2",  # blue
    "sovereign_equity_v02": "#009E73",  # bluish green
}
STYLES = {
    "pure_capitalism": "-",
    "nordic_social_democracy": "--",
    "sovereign_equity_v02": "-",
}
SHOCKS = {0.50: "Mild", 0.65: "Severe", 0.75: "Transformative"}
ALIASES = {
    "sovereign_equity": "sovereign_equity_v02",
    "sovereign_equity_v2": "sovereign_equity_v02",
    "pure_capitalism_regime": "pure_capitalism",
    "nordic": "nordic_social_democracy",
}

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "figure.titlesize": 13,
    "figure.titleweight": "bold",
    "axes.grid": True,
    "grid.color": "#E3E7EB",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

REQUIRED_COLUMNS = (
    "scenario", "gamma_end", "regime", "year", "gdp_potential", "gdp_realized",
    "demand_utilization", "tfp", "income_gini", "wealth_gini",
    "median_real_income", "top10_after_tax_income", "fiscal_balance_pct_gdp",
    "csef_to_gdp", "ubc_dividend_per_capita", "cost_of_living_index",
)


# --------------------------------------------------------------------------- #
# Data helpers -- tolerant to capitalization and 0- vs 1-indexed years.
# --------------------------------------------------------------------------- #
def _norm_regime(value: object) -> str:
    key = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    return ALIASES.get(key, key)


def _regime_rows(df: pd.DataFrame, regime: str) -> pd.DataFrame:
    if "regime" not in df.columns:
        return df
    return df.loc[df["regime"].map(_norm_regime) == regime]


def _shock_rows(df: pd.DataFrame, gamma: float) -> pd.DataFrame:
    """Select a shock by gamma_end; fall back to the scenario label if needed."""
    token = SHOCKS[gamma].lower()
    if "gamma_end" in df.columns:
        values = pd.to_numeric(df["gamma_end"], errors="coerce").to_numpy(dtype=float)
        mask = np.isclose(values, gamma, atol=1e-6)
        if "scenario" in df.columns:
            label_mask = (
                df["scenario"].astype(str).str.lower().str.contains(token, regex=False)
                .fillna(False).to_numpy()
            )
            if (mask & label_mask).any():  # only tighten when labels actually match
                mask = mask & label_mask
        if mask.any():
            return df.loc[mask]
    if "scenario" in df.columns:
        mask = (
            df["scenario"].astype(str).str.lower().str.contains(token, regex=False)
            .fillna(False)
        )
        if mask.any():
            return df.loc[mask]
    return df


def _series(ax, sub: pd.DataFrame, column: str) -> None:
    for regime in REGIMES:
        part = _regime_rows(sub, regime).sort_values("year")
        if part.empty or column not in part.columns:
            continue
        ax.plot(
            pd.to_numeric(part["year"]) + 1, pd.to_numeric(part[column]),
            color=COLORS[regime], linestyle=STYLES[regime], linewidth=2.1,
            marker="o", markersize=2.8, markevery=5, label=LABELS[regime],
        )


def _end_labels(ax, sub: pd.DataFrame, column: str, fmt: str) -> None:
    """Print each regime's final value at the right edge of the panel."""
    items = []
    for regime in REGIMES:
        part = _regime_rows(sub, regime).sort_values("year")
        if part.empty or column not in part.columns:
            continue
        x = float(pd.to_numeric(part["year"]).iloc[-1]) + 1.0
        y = float(pd.to_numeric(part[column]).iloc[-1])
        items.append((y, x, regime))
    for rank, (y, x, regime) in enumerate(sorted(items)):
        offset = (rank - (len(items) - 1) / 2) * 8  # avoid colliding end labels
        ax.annotate(
            fmt.format(y), xy=(x, y), xytext=(5, offset), textcoords="offset points",
            ha="left", va="center", fontsize=8.0, fontweight="bold",
            color=COLORS[regime],
        )
    ax.margins(x=0.16, y=0.14)


def _panel(ax, title: str, ylabel: str, xlabel: str = "Year") -> None:
    ax.set_title(title, loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.tick_params(length=0)


def _figure_legend(fig: plt.Figure, ax: plt.Axes) -> None:
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))  # keeps first occurrence, preserves order
    fig.legend(
        unique.values(), unique.keys(), loc="lower center", ncol=3,
        frameon=False, bbox_to_anchor=(0.5, 0.012),
    )


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# The three core charts.
# --------------------------------------------------------------------------- #
def make_dashboard(df: pd.DataFrame, path: Path) -> Path:
    severe = _shock_rows(df, 0.65)
    specs = [
        ("wealth_gini", "Wealth Gini (lower = more equal)", "{:.2f}"),
        ("income_gini", "Income Gini (lower = more equal)", "{:.2f}"),
        ("median_real_income", "Median Real Income (index)", "{:.2f}"),
        ("top10_after_tax_income", "Top-10% After-Tax Upside (index)", "{:.1f}"),
        ("fiscal_balance_pct_gdp", "Fiscal Balance (% of GDP)", "{:+.1f}%"),
        ("demand_utilization", "Demand Utilization (realized / potential)", "{:.2f}"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8), sharex=True)
    for ax, (column, title, fmt) in zip(axes.flat, specs):
        _series(ax, severe, column)
        _end_labels(ax, severe, column, fmt)
        _panel(ax, title, "")
        if column == "fiscal_balance_pct_gdp":
            ax.axhline(0, color="#888888", linewidth=0.9, linestyle=":")
    fig.suptitle("Severe AI Shock (65% Automation Weight): 30-Year Simulation")
    fig.text(
        0.5, 0.052,
        "Year 30 values labelled at right · 3 stylized regimes · 2,000 households · solid = Capitalism / Sovereign Equity, dashed = Nordic",
        ha="center", fontsize=8.5, color="#555555",
    )
    _figure_legend(fig, axes[0, 0])
    fig.tight_layout(rect=[0, 0.085, 1, 0.94])
    return _save(fig, path)


def _value_at(df: pd.DataFrame, gamma: float, regime: str, column: str, year: float) -> float:
    part = _regime_rows(_shock_rows(df, gamma), regime)
    part = part.loc[np.isclose(pd.to_numeric(part["year"]), year)]
    if part.empty or column not in part.columns:
        return np.nan
    return float(pd.to_numeric(part[column], errors="coerce").iloc[-1])


def make_scenario_comparison(df: pd.DataFrame, path: Path) -> Path:
    """2x2 small multiples of grouped bars at the terminal year."""
    years = pd.to_numeric(df["year"], errors="coerce").dropna()
    year = 29.0 if (years == 29).any() else float(years.max())
    gammas = [0.50, 0.65, 0.75]
    specs = [
        ("wealth_gini", "Wealth Gini", "{:.2f}"),
        ("median_real_income", "Median Real Income", "{:,.0f}"),
        ("fiscal_balance_pct_gdp", "Fiscal Balance (% of GDP)", "{:+.1f}"),
        ("gdp_realized", "Realized GDP", "{:,.0f}"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.2))
    width = 0.25
    x = np.arange(len(gammas))
    for ax, (column, title, fmt) in zip(axes.flat, specs):
        for i, regime in enumerate(REGIMES):
            values = [_value_at(df, g, regime, column, year) for g in gammas]
            bars = ax.bar(
                x + (i - 1) * width, values, width, label=LABELS[regime],
                color=COLORS[regime], edgecolor="white", linewidth=0.6,
            )
            for bar, value in zip(bars, values):
                if np.isfinite(value):
                    ax.annotate(
                        fmt.format(value),
                        (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=6.5, color="#333333",
                        rotation=0,
                    )
        ax.set_xticks(x)
        ax.set_xticklabels([f"{SHOCKS[g]}\nγ = {g:.2f}" for g in gammas])
        _panel(ax, title, column.replace("_", " ").title(), xlabel="AI Shock Scenario")
        if column == "fiscal_balance_pct_gdp":
            ax.axhline(0, color="#555555", linewidth=0.9, linestyle=":")
    _figure_legend(fig, axes[0, 0])
    fig.suptitle(f"End-State Regime Comparison — Year {year:g} Across AI Shocks")
    fig.text(
        0.5, 0.052,
        "Bars grouped by shock; higher median income / fiscal balance and lower wealth Gini are preferable.",
        ha="center", fontsize=8, color="#555555",
    )
    fig.tight_layout(rect=[0, 0.085, 1, 0.94])
    return _save(fig, path)


def make_mechanics(df: pd.DataFrame, path: Path) -> Path:
    severe = _shock_rows(df, 0.65)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))

    ax = axes[0]
    ax_right = ax.twinx()
    for regime in REGIMES:
        part = _regime_rows(severe, regime).sort_values("year")
        if part.empty:
            continue
        xs = pd.to_numeric(part["year"])
        ax.plot(xs, pd.to_numeric(part["csef_to_gdp"]), color=COLORS[regime],
                linestyle=STYLES[regime], linewidth=2.0, label=LABELS[regime])
        if "ubc_dividend_per_capita" in part.columns:
            ax_right.plot(xs, pd.to_numeric(part["ubc_dividend_per_capita"]),
                          color=COLORS[regime], linestyle=":", linewidth=1.7, alpha=0.85)
    _panel(ax, "Sovereign Commons vs. Citizen Dividend", "CSEF / GDP")
    ax_right.set_ylabel("UBC dividend per capita", color="#444444")
    ax_right.grid(False)
    ax.margins(x=0.05)
    handles = [
        Line2D([0], [0], color=COLORS[r], linestyle=STYLES[r], linewidth=2,
               label=LABELS[r]) for r in REGIMES
    ] + [
        Line2D([0], [0], color="#444444", linestyle=":", linewidth=1.7,
               label="UBC dividend (right axis)"),
    ]
    ax.legend(handles=handles, loc="upper left", frameon=True, framealpha=0.9)

    ax = axes[1]
    _series(ax, severe, "cost_of_living_index")
    _end_labels(ax, severe, "cost_of_living_index", "{:,.1f}")
    _panel(ax, "Cost-of-Living Index (Severe AI)", "Index")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(dict(zip(labels, handles)).values(), dict(zip(labels, handles)).keys(),
              loc="upper left", frameon=True, framealpha=0.9)

    fig.suptitle("Sovereign Equity v0.2 — Transmission Mechanics Under Severe AI")
    fig.text(
        0.5, 0.015,
        "CSEF ownership and the constitutional 3.5% UBC draw are ring-fenced; the cost index tests dividend capture by rents.",
        ha="center", fontsize=8, color="#555555",
    )
    fig.tight_layout(rect=[0, 0.05, 1, 0.93])
    return _save(fig, path)


# --------------------------------------------------------------------------- #
# Optional 2D sensitivity sweep (requires model.py).
# --------------------------------------------------------------------------- #
CANDIDATE_OVERRIDES = {
    "housing_supply_elasticity": (0.4, 1.0, 1.8),
    "capital_flight_rate": (0.0, 0.10, 0.25),
}


def _load_model():
    """Load model.py by path so this script works from any CWD."""
    source = HERE / "model.py"
    if not source.is_file():
        return None
    name = "_sovereign_equity_model_for_charts"
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _probes_work(model, key: str, low: float, high: float) -> bool:
    """Accept only overrides the model uses; never crash on unknown keys."""
    try:
        runs = [
            model.run_simulation(
                "sovereign_equity_v02", gamma_end=0.65, years=3, n_agents=64,
                seed=1, overrides={key: value},
            )
            for value in (low, high)
        ]
        return (
            all(isinstance(out, pd.DataFrame) and not out.empty for out in runs)
            and not runs[0].equals(runs[1])  # ignored keys yield identical frames
        )
    except Exception:
        return False


def run_sensitivity(model, path: Path) -> Path | None:
    key_values = next(
        ((key, values) for key, values in CANDIDATE_OVERRIDES.items()
         if _probes_work(model, key, values[0], values[-1])),
        None,
    )
    records = []
    override_values = (None,) if key_values is None else key_values[1]
    override_key = "baseline" if key_values is None else key_values[0]
    try:
        for gamma in SHOCKS:
            for value in override_values:
                overrides = {} if value is None else {override_key: value}
                out = model.run_simulation(
                    "sovereign_equity_v02", gamma_end=gamma, years=30,
                    n_agents=400, seed=42, overrides=overrides,
                )
                final = out.loc[pd.to_numeric(out["year"]).idxmax()]
                records.append({
                    "gamma": gamma,
                    "override": "baseline" if value is None else float(value),
                    "Wealth Gini": float(final["wealth_gini"]),
                    "Fiscal Balance": float(final["fiscal_balance_pct_gdp"]),
                })
    except Exception as exc:  # sensitivity is an audit, not a build gate
        print(f"warning: sensitivity sweep skipped ({type(exc).__name__}: {exc})")
        return None

    frame = pd.DataFrame(records)

    def pivot_for(column: str) -> pd.DataFrame:
        table = frame.pivot(index="gamma", columns="override", values=column)
        return table.sort_index(axis=0).sort_index(axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for ax, (column, fmt) in zip(
        axes, [("Wealth Gini", "{:.2f}"), ("Fiscal Balance", "{:+.1f}")]
    ):
        table = pivot_for(column)
        image = ax.imshow(table.to_numpy(dtype=float), cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(table.columns)),
                      [f"{v:g}" if isinstance(v, (int, float, np.number)) else str(v)
                       for v in table.columns], fontsize=8)
        ax.set_yticks(range(len(table.index)),
                      [f"{SHOCKS[g]}\n{g:.2f}" for g in table.index], fontsize=8)
        ax.set_xlabel(f"{override_key} override")
        ax.set_title(column)
        ax.grid(False)
        for i in range(table.shape[0]):
            for j in range(table.shape[1]):
                value = table.iloc[i, j]
                ax.text(j, i, fmt.format(value), ha="center", va="center",
                        fontsize=8, color="white" if abs(value) > np.nanmax(np.abs(table.to_numpy())) * 0.55 else "black")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Sovereign Equity v0.2 — Sensitivity Audit (End of Run)")
    fig.text(
        0.5, 0.015,
        f"Sweep over AI shock γ end and {override_key} · n=400 agents, seed=42; warmer = higher value.",
        ha="center", fontsize=8, color="#555555",
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.93])
    return _save(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV,
                        help=f"input timeseries (default: {DEFAULT_CSV})")
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR,
                        help=f"chart directory (default: {DEFAULT_OUTDIR})")
    parser.add_argument("--sensitivity", action="store_true",
                        help="require the sensitivity sweep (fails if model.py is missing)")
    parser.add_argument("--no-sensitivity", action="store_true",
                        help="skip the sweep even when model.py is importable")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise SystemExit(f"{args.csv}: missing required columns: {', '.join(missing)}")
    args.outdir.mkdir(parents=True, exist_ok=True)

    written = [
        make_dashboard(df, args.outdir / "dashboard_severe_ai.png"),
        make_scenario_comparison(df, args.outdir / "scenario_comparison.png"),
        make_mechanics(df, args.outdir / "sovereign_equity_mechanics.png"),
    ]
    model = _load_model()
    if args.sensitivity and model is None:
        raise SystemExit("--sensitivity requires model.py alongside visualize.py")
    if model is not None and not args.no_sensitivity:
        sweep = run_sensitivity(model, args.outdir / "sensitivity_audit.png")
        if sweep is not None:
            written.append(sweep)
    for path in written:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
