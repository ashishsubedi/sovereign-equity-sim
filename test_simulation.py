"""Sanity tests for the sovereign-equity simulation (run with pytest)."""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from model import REGIMES, run_simulation  # noqa: E402

REGIME_NAMES = list(REGIMES) if not isinstance(REGIMES, dict) else list(REGIMES.keys())
SHOCKS = (0.50, 0.65, 0.75)
SHOCK_IDS = ("mild", "severe", "transformative")


@lru_cache(maxsize=None)
def cached_run(regime: str, gamma: float, n_agents: int = 2000, years: int = 30,
               seed: int = 42) -> pd.DataFrame:
    return run_simulation(regime, gamma_end=gamma, years=years,
                          n_agents=n_agents, seed=seed)


def first_row(df: pd.DataFrame) -> pd.Series:
    return df.loc[df["year"].idxmin()] if "year" in df.columns else df.iloc[0]


def last_row(df: pd.DataFrame) -> pd.Series:
    return df.loc[df["year"].idxmax()] if "year" in df.columns else df.iloc[-1]


# 1. Initial calibration matches empirical anchors.
@pytest.mark.parametrize("regime", REGIME_NAMES)
def test_initial_calibration(regime):
    initial = first_row(cached_run(regime, 0.65, n_agents=1000))
    assert 0.35 <= float(initial["income_gini"]) <= 0.50
    assert 0.68 <= float(initial["wealth_gini"]) <= 0.82


# 2. Same seed must produce bit-for-bit identical trajectories.
@pytest.mark.parametrize("regime", REGIME_NAMES)
def test_determinism(regime):
    kwargs = dict(gamma_end=0.65, years=10, n_agents=500, seed=7)
    a = run_simulation(regime, **kwargs)
    b = run_simulation(regime, **kwargs)
    pd.testing.assert_frame_equal(a, b)


# 3. No NaNs/infs, and the core price/quantity series stay strictly positive.
@pytest.mark.parametrize("gamma,shock_id", list(zip(SHOCKS, SHOCK_IDS)), ids=SHOCK_IDS)
@pytest.mark.parametrize("regime", REGIME_NAMES)
def test_numerical_stability(regime, gamma, shock_id):
    df = cached_run(regime, gamma, n_agents=500, years=30)
    numeric = df.select_dtypes(include=[np.number])
    assert np.isfinite(numeric.to_numpy(dtype=float)).all(), "NaN or inf in output"
    for column in ("gdp_potential", "gdp_realized", "tfp", "cost_of_living_index"):
        assert (pd.to_numeric(df[column]) > 0).all(), f"{column} must stay positive"


# 4. Directional claims under the transformative shock.
def test_transformative_directionalism():
    pc = last_row(cached_run("pure_capitalism", 0.75))
    nordic = last_row(cached_run("nordic_social_democracy", 0.75))
    se = last_row(cached_run("sovereign_equity_v02", 0.75))

    # Broad ownership beats compounding private concentration.
    assert float(se["wealth_gini"]) < float(pc["wealth_gini"])
    # Ring-fenced CSEF + destination levy keep the fiscal balance stronger.
    assert float(se["fiscal_balance_pct_gdp"]) > float(nordic["fiscal_balance_pct_gdp"])
    # Low labor tax preserves builder upside that a 45% labor tax erodes.
    assert float(se["top10_after_tax_income"]) > float(nordic["top10_after_tax_income"])
