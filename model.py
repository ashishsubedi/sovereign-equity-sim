"""Sovereign Equity v0.2 simulation engine.

Units: one household is the unit of account.  Aggregate output at t=0 is
normalised to 1.0 per household (Y0 = 1), initial mean wealth is 3.0
(wealth/income ratio of 3), and ``estate_cap = 78`` is ~26x mean wealth,
the model analogue of the $30M dynastic threshold.  All flows are per
household unless a name says otherwise (``csef_to_gdp`` is an aggregate
ratio, ``ubc_dividend_per_capita`` is a per-household flow).

Public API:
    RegimeConfig, REGIMES, run_simulation(...)
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

RHO = 0.45          # CES: sigma = 1/(1-rho) = 1.82 > 1 (AI substitutability)
GAMMA_0 = 0.35      # initial capital/AI weight
MORTALITY = 0.02    # annual fraction of estates entering generational diffusion


@dataclass
class RegimeConfig:
    """All tunable regime knobs; ``overrides`` may replace any field."""

    name: str
    tau_labor: float
    tau_cap: float
    tau_dst: float                  # destination levy on automated final consumption
    equity_warrant_rate: float      # annual non-voting share issuance from mature firms
    equity_cap: float               # cumulative CSEF ownership ceiling
    tau_land: float
    estate_cap: float               # wealth threshold above which diffusion applies
    estate_diffusion_rate: float    # share of excess estates recycled to CSEF + youth
    youth_grant_share: float        # slice of diffusion routed to Youth Capital Grants
    csef_draw_rate: float           # constitutional draw on 5-yr trailing CSEF value
    liquid_dividend_share: float    # 70% liquid UBC / 30% cost-lowering commons
    housing_supply_elasticity: float
    commons_share: float            # share of draw spent on health/energy commons
    capital_flight_rate: float      # leak of automated rent abroad / tax arbitrage
    base_tfp_growth: float
    nordic_displacement_benefit: float  # obligations per displaced worker (Nordic only)
    land_rent_share: float          # land rent / GDP
    investment_share: float         # gross investment / potential GDP
    depreciation: float

    @property
    def has_csef(self) -> bool:
        return (self.equity_cap > 0 or self.csef_draw_rate > 0
                or self.estate_diffusion_rate > 0)


REGIMES = {
    "pure_capitalism": RegimeConfig(
        name="pure_capitalism", tau_labor=0.15, tau_cap=0.15, tau_dst=0.0,
        equity_warrant_rate=0.0, equity_cap=0.0, tau_land=0.0, estate_cap=78.0,
        estate_diffusion_rate=0.0, youth_grant_share=0.0, csef_draw_rate=0.0,
        liquid_dividend_share=0.0, housing_supply_elasticity=0.40,
        commons_share=0.0, capital_flight_rate=0.05, base_tfp_growth=0.015,
        nordic_displacement_benefit=0.0, land_rent_share=0.15,
        investment_share=0.20, depreciation=0.06,
    ),
    "nordic_social_democracy": RegimeConfig(
        name="nordic_social_democracy", tau_labor=0.45, tau_cap=0.25, tau_dst=0.0,
        equity_warrant_rate=0.0, equity_cap=0.0, tau_land=0.005, estate_cap=78.0,
        estate_diffusion_rate=0.0, youth_grant_share=0.0, csef_draw_rate=0.0,
        liquid_dividend_share=0.0, housing_supply_elasticity=0.50,
        commons_share=0.15, capital_flight_rate=0.08, base_tfp_growth=0.015,
        nordic_displacement_benefit=0.35, land_rent_share=0.15,
        investment_share=0.20, depreciation=0.06,
    ),
    "sovereign_equity_v02": RegimeConfig(
        name="sovereign_equity_v02", tau_labor=0.15, tau_cap=0.15, tau_dst=0.06,
        equity_warrant_rate=0.01, equity_cap=0.10, tau_land=0.012, estate_cap=78.0,
        estate_diffusion_rate=0.55, youth_grant_share=0.50, csef_draw_rate=0.035,
        liquid_dividend_share=0.70, housing_supply_elasticity=1.30,
        commons_share=0.30, capital_flight_rate=0.01, base_tfp_growth=0.015,
        nordic_displacement_benefit=0.0, land_rent_share=0.15,
        investment_share=0.20, depreciation=0.06,
    ),
}


COLUMNS = [
    "scenario", "gamma_end", "regime", "year", "gdp_potential", "gdp_realized",
    "demand_utilization", "tfp", "income_gini", "wealth_gini",
    "median_real_income", "top10_after_tax_income", "fiscal_balance_pct_gdp",
    "csef_to_gdp", "ubc_dividend_per_capita", "cost_of_living_index",
]


def _gini(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    n = x.size
    total = x.sum()
    if n == 0 or total <= 0:
        return 0.0
    return (2.0 * np.dot(np.arange(1, n + 1), x) - (n + 1) * total) / (n * total)


def _fit_power(raw: np.ndarray, target_gini: float, target_mean: float | None,
               income_split: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """Monotone power transform fitted to a target Gini (bisection)."""
    def transformed(p: float) -> np.ndarray:
        y = raw ** p
        return y / y.mean()

    def score(p: float) -> float:
        y = transformed(p)
        if income_split is None:
            return _gini(y)
        lw, cw, net_tax = income_split
        inc = (1.0 - net_tax) * (0.65 * (y * lw) / (y * lw).sum()
                                 + 0.35 * (y * cw) / (y * cw).sum())
        return _gini(inc)

    lo, hi = 0.05, 8.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if score(mid) < target_gini:
            lo = mid
        else:
            hi = mid
    y = transformed((lo + hi) / 2.0)
    return y if target_mean is None else y * target_mean / y.mean()


def run_simulation(
    regime_name: str,
    gamma_end: float = 0.65,
    years: int = 30,
    n_agents: int = 2000,
    seed: int = 42,
    overrides: dict | None = None,
) -> pd.DataFrame:
    """Run one regime under one AI-automation scenario; return a yearly DataFrame."""
    if regime_name not in REGIMES:
        raise KeyError(f"Unknown regime {regime_name!r}; choose from {list(REGIMES)}")
    cfg = replace(REGIMES[regime_name], **(overrides or {}))
    rng = np.random.default_rng(seed)

    # --- Households: 10% builders, 50% skilled/middle, 40% baseline/service ---
    n_b = int(round(0.10 * n_agents))
    n_s = int(round(0.50 * n_agents))
    archetype = np.concatenate([np.zeros(n_b), np.ones(n_s),
                                np.full(n_agents - n_b - n_s, 2.0)])
    is_builder = archetype == 0
    is_skilled = archetype == 1
    mpc = np.where(is_builder, 0.35, np.where(is_skilled, 0.70, 0.88))
    # Founders hold most of their income as capital claims; workers mostly labor.
    kappa = np.where(is_builder, 0.55, np.where(is_skilled, 0.12, 0.03))

    raw_earn = np.where(
        is_builder, rng.lognormal(np.log(7.0), 0.45, n_agents),
        np.where(is_skilled, rng.lognormal(np.log(1.1), 0.30, n_agents),
                 rng.lognormal(np.log(0.5), 0.25, n_agents)),
    )
    # Calibrate the *after-tax* t=0 income Gini so all regimes start at ~0.42
    # despite different labor/capital tax incidence across archetypes.
    net_tax = cfg.tau_labor * (1.0 - kappa) + cfg.tau_cap * kappa
    earn = _fit_power(raw_earn, 0.42, 1.0,
                      income_split=(1.0 - kappa, kappa, net_tax))
    # Shares are mean-normalised: each household's income is its share of
    # per-household aggregate output, so mean income = 1 at t=0.
    lab_w = earn * (1.0 - kappa)
    cap_w = earn * kappa
    lab_w /= lab_w.mean()
    cap_w /= cap_w.mean()

    raw_wealth = np.where(
        is_builder, rng.lognormal(np.log(38.0), 0.55, n_agents),
        np.where(is_skilled, rng.lognormal(np.log(2.4), 0.50, n_agents),
                 rng.lognormal(np.log(0.7), 0.45, n_agents)),
    )
    wealth = _fit_power(raw_wealth, 0.75, 3.0)

    # --- Supply-side state: K0=L0=A0=Y0=1 is consistent with gamma0=0.35 ---
    A, K, L = 1.0, 1.0, 1.0
    equity_stake = 0.0
    csef = 0.0
    csef_history: list[float] = []
    rows = []

    # Government baseline spending matches full-employment base tax revenue.
    g_share = cfg.tau_labor * 0.65 + cfg.tau_cap * 0.35
    mpc_mean = float(mpc.mean())
    non_builder_mask = ~is_builder
    non_builder_share = float(non_builder_mask.mean())
    mpc_non_builder = float(mpc[non_builder_mask].mean())

    builder_ref_return = 1.0 - 0.15 - 0.5 * 0.15
    col = 1.0
    for t in range(max(years, 0)):
        progress = t / max(years - 1, 1)
        gamma = GAMMA_0 + (gamma_end - GAMMA_0) * progress
        denom = gamma * K ** RHO + (1.0 - gamma) * L ** RHO
        y_pot = A * denom ** (1.0 / RHO)
        labor_share = (1.0 - gamma) * L ** RHO / denom
        capital_share = 1.0 - labor_share
        csef_own = min(cfg.equity_cap, equity_stake)
        private_cap_share = capital_share * (1.0 - csef_own)

        # Dynamic private capital ownership: at t=0 use calibrated cap_w,
        # then evolve with household wealth so r > g and Youth Grants both work.
        dyn_cap_w = wealth / max(float(wealth.mean()), 1e-12) if t > 0 else cap_w

        # Income per unit of realized output (linear, so demand clears cleanly).
        lab_per_y = labor_share * lab_w
        cap_per_y = private_cap_share * dyn_cap_w
        dst_per_y = cfg.tau_dst * capital_share
        auto_base = 0.70 * cap_per_y + 0.30 * lab_per_y
        auto_base /= max(float(auto_base.mean()), 1e-12)
        net_per_y = ((1.0 - cfg.tau_labor) * lab_per_y
                     + (1.0 - cfg.tau_cap) * cap_per_y
                     - dst_per_y * auto_base)

        # Constitutional draw: 3.5% of 5-year trailing CSEF value (70% liquid UBC,
        # 30% physical commons spent on healthcare + community clean energy).
        draw = cfg.csef_draw_rate * float(np.mean(csef_history[-5:])) if csef_history else 0.0
        dividend_pc = draw * cfg.liquid_dividend_share
        commons_spend = draw * cfg.commons_share

        # Nordic displacement benefits: transfers routed to non-builder households
        # (fairly cushioning workers at the cost of fiscal deficits as payrolls shrink).
        displaced = max(0.0, 1.0 - labor_share / 0.65)
        obligations = cfg.nordic_displacement_benefit * displaced * y_pot
        nordic_transfer_vec = np.where(
            non_builder_mask, obligations / max(non_builder_share, 1e-6), 0.0
        )

        # Demand clearing: Y = MPC-weighted disposable income + I + G_base + commons.
        # Retained CSEF capital inflows are reinvested in productive capital (stock-flow
        # consistent, avoiding an artificial cash-hoarding leak).
        invest = cfg.investment_share * y_pot
        g_base = g_share * y_pot
        csef_reinvest_rate = (
            (csef_own * capital_share + dst_per_y + cfg.tau_land * cfg.land_rent_share)
            if cfg.has_csef else 0.0
        )
        mpc_income = float(np.mean(mpc * net_per_y)) + csef_reinvest_rate
        const_demand = (
            mpc_mean * dividend_pc
            + commons_spend
            + mpc_non_builder * obligations
            + invest
            + g_base
        )
        y_raw = const_demand / (1.0 - mpc_income) if mpc_income < 0.99 else np.inf
        utilization = min(1.0, y_raw / y_pot)
        gdp_real = y_pot * utilization
        excess_demand = max(0.0, y_raw / y_pot - 1.0)

        disposable = gdp_real * net_per_y + dividend_pc + nordic_transfer_vec
        consumption = mpc * disposable

        # Fiscal balance (ring-fenced CSEF levies excluded from general budget).
        revenue = (cfg.tau_labor * labor_share + cfg.tau_cap * private_cap_share) * gdp_real
        if not cfg.has_csef:
            revenue += (dst_per_y + cfg.tau_land * cfg.land_rent_share) * gdp_real
        total_gov_spend = g_base + obligations
        fiscal_pct = 100.0 * (revenue - total_gov_spend) / max(gdp_real, 1e-12)

        # CSEF accumulation: compounds at real portfolio return (~5% real, Norway GPFG
        # analogue) plus equity claims, destination AI levy, land capture, and diffusion.
        cap_to_csef = csef_own * capital_share * gdp_real
        dst_revenue = dst_per_y * gdp_real
        land_revenue = cfg.tau_land * cfg.land_rent_share * gdp_real
        estate_excess = np.maximum(wealth - cfg.estate_cap, 0.0)
        estate_tax_vec = cfg.estate_diffusion_rate * MORTALITY * estate_excess
        diffusion = float(estate_tax_vec.mean())
        youth_grants = diffusion * cfg.youth_grant_share
        r_csef = 0.05 if cfg.has_csef else 0.0
        csef = (
            csef * (1.0 + r_csef)
            + cap_to_csef
            + (dst_revenue + land_revenue if cfg.has_csef else 0.0)
            + diffusion * (1.0 - cfg.youth_grant_share)
            - draw
        )
        csef = max(0.0, csef)
        csef_history.append(csef)

        mature_share = min(0.80, 0.25 + 0.60 * progress) if cfg.equity_cap > 0 else 0.0
        if cfg.equity_cap > 0:
            equity_stake = min(cfg.equity_cap,
                               equity_stake + cfg.equity_warrant_rate * mature_share)
        # Endogenous TFP: builder incentive, talent flight, capital flight, grants.
        builder_return = 1.0 - cfg.tau_labor - 0.5 * cfg.tau_cap
        incentive = builder_return / builder_ref_return
        grant_boost = 0.0025 if cfg.estate_diffusion_rate > 0 and cfg.youth_grant_share > 0 else 0.0
        tfp_growth = (cfg.base_tfp_growth * (0.55 + 0.45 * incentive)
                      - 0.025 * max(0.0, cfg.tau_labor - 0.15)
                      - 0.03 * cfg.capital_flight_rate + grant_boost)
        A *= max(1.0 + tfp_growth, 0.98)
        K = (1.0 - cfg.depreciation) * K + invest

        # Cost of living: liquid transfers bidding against inelastic housing,
        # damped by land capture, modular supply and the cost-lowering commons.
        liquid_intensity = (dividend_pc + obligations) / max(gdp_real, 1e-12)
        inflation = 0.12 * liquid_intensity / max(cfg.housing_supply_elasticity, 0.05)
        inflation += 0.04 * excess_demand
        inflation *= (1.0 - 0.5 * cfg.commons_share)
        inflation *= (1.0 - 0.4 * min(cfg.tau_land / 0.012, 1.0))

        if t == 0:
            col = 1.0
        else:
            col *= 1.0 + inflation

        rows.append({
            "scenario": gamma_end,
            "gamma_end": gamma_end,
            "regime": cfg.name,
            "year": t,
            "gdp_potential": y_pot,
            "gdp_realized": gdp_real,
            "demand_utilization": utilization,
            "tfp": A,
            "income_gini": _gini(disposable),
            # Every citizen holds a non-transferable UBC claim on the CSEF, so
            # broad wealth includes the per-household fund value.
            "wealth_gini": _gini(wealth + csef),
            "median_real_income": float(np.median(disposable) / col),
            "top10_after_tax_income": float(np.sort(disposable)[-max(1, n_agents // 10):].mean()),
            "fiscal_balance_pct_gdp": fiscal_pct,
            "csef_to_gdp": csef / max(gdp_real, 1e-12),
            "ubc_dividend_per_capita": dividend_pc,
            "cost_of_living_index": col,
        })

        # Wealth update: savings minus estate diffusion tax, plus non-consumable
        # Youth Capital Grants routed to non-builder households (per-household scale).
        youth_grant_vec = np.where(
            non_builder_mask, youth_grants / max(non_builder_share, 1e-6), 0.0
        )
        wealth = np.maximum(
            0.01,
            wealth + (disposable - consumption) - estate_tax_vec + youth_grant_vec,
        )

    return pd.DataFrame(rows, columns=COLUMNS)
