"""Run the 3 regimes x 3 automation scenarios and write results/."""

from pathlib import Path

import numpy as np
import pandas as pd

from model import REGIMES, run_simulation

SCENARIOS = {"mild": 0.50, "severe": 0.65, "transformative": 0.75}
OUT = Path(__file__).resolve().parent / "results"


def main() -> None:
    frames = []
    for name, gamma_end in SCENARIOS.items():
        for regime in REGIMES:
            df = run_simulation(regime, gamma_end=gamma_end)
            df.insert(0, "scenario_name", name)
            frames.append(df)

    timeseries = pd.concat(frames, ignore_index=True)
    summary = (timeseries.groupby(["scenario_name", "gamma_end", "regime"], sort=False)
               .tail(1).reset_index(drop=True))

    # Definition of done: finite numbers, correct shape, economically sane.
    for label, frame in (("timeseries", timeseries), ("summary", summary)):
        numeric = frame.select_dtypes(include=[np.number])
        assert np.isfinite(numeric.to_numpy()).all(), f"{label} contains NaN/inf"
    assert len(timeseries) == len(SCENARIOS) * len(REGIMES) * 30
    assert timeseries.groupby(["scenario_name", "regime"]).size().eq(30).all()
    assert timeseries["gdp_potential"].gt(0).all()
    assert timeseries["demand_utilization"].between(0, 1).all()
    ginis = timeseries[["income_gini", "wealth_gini"]]
    assert (ginis.ge(0) & ginis.le(1)).all().all()
    assert timeseries["cost_of_living_index"].ge(1).all()
    assert timeseries["ubc_dividend_per_capita"].ge(0).all()
    initial = timeseries[timeseries["year"] == 0]
    assert initial["income_gini"].ge(0.39).all() and initial["income_gini"].le(0.45).all()
    assert initial["wealth_gini"].ge(0.71).all() and initial["wealth_gini"].le(0.79).all()
    assert (timeseries.loc[timeseries["regime"] == "pure_capitalism",
                           "ubc_dividend_per_capita"] == 0).all()
    assert (summary.loc[summary["regime"] == "sovereign_equity_v02", "csef_to_gdp"] > 0).all()

    OUT.mkdir(parents=True, exist_ok=True)
    timeseries.to_csv(OUT / "timeseries.csv", index=False)
    summary.to_csv(OUT / "summary.csv", index=False)

    print(f"Wrote {len(timeseries)} rows -> {OUT / 'timeseries.csv'}")
    print(f"Wrote {len(summary)} rows -> {OUT / 'summary.csv'}")
    print("\nYear-29 comparison:")
    cols = ["scenario_name", "regime", "gdp_realized", "demand_utilization", "tfp",
            "income_gini", "wealth_gini", "median_real_income",
            "fiscal_balance_pct_gdp", "csef_to_gdp", "ubc_dividend_per_capita",
            "cost_of_living_index"]
    print(summary[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
