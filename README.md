# Sovereign Equity Simulation

A standalone, reproducible toy macroeconomic and agent-based simulation comparing **Pure Capitalism**, **Nordic Social Democracy**, and **Sovereign Equity (v0.2)** across 30-year AI automation shocks.

- **Interactive Playground (no install required):** https://ashishsubedi.github.io/sovereign-equity-sim/
- **Companion Essay:** [Sovereign Equity After Capitalism](https://asubedi.com.np/blog/sovereign-equity-after-capitalism/)

> **Note:** This is a transparent toy model designed to test structural mechanisms and failure modes—not a forecast or policy prescription. Every equation lives in ~345 lines of readable Python in [`model.py`](model.py).

## Quick Start (Python)

```bash
git clone https://github.com/ashishsubedi/sovereign-equity-sim.git
cd sovereign-equity-sim

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Verify all 16 sanity & directional tests
pytest -q

# 2. Run the 3 regimes x 3 AI shocks (Mild 50%, Severe 65%, Transformative 75%)
python run_experiments.py

# 3. Generate publication charts (writes PNGs to charts/)
python visualize.py
```

### Additional Analysis Scripts

```bash
# 40-configuration Pareto sweep (equity cap x destination levy x draw rate)
python pareto_sweep.py

# 4 adversarial stress tests (capital flight, NIMBY housing, political raid, automation cliff)
python stress_audit.py

# Real-world regime benchmark (US, EU DE/FR, Singapore, China vs. Sovereign Equity)
python real_world_benchmark.py
```

## Custom Parameter Experiments

Import `run_simulation` directly and pass any `RegimeConfig` field via `overrides`:

```python
from model import run_simulation

df = run_simulation(
    "sovereign_equity_v02",
    gamma_end=0.75,
    years=30,
    n_agents=2000,
    seed=42,
    overrides={
        "csef_draw_rate": 0.05,
        "tau_dst": 0.12,
        "equity_warrant_rate": 0.02,
        "equity_cap": 0.30,
        "liquid_dividend_share": 0.70,
        "commons_share": 0.30,
        "estate_diffusion_rate": 0.55,
        "estate_cap": 78.0,  # ~26x mean wealth ($30M analogue)
    },
)
print(df.iloc[-1])
```

## Repository Contents

| File | Description |
| :--- | :--- |
| `model.py` | Core CES + agent-based + sovereign-fund simulation engine (`RegimeConfig`, `REGIMES`, `run_simulation`). |
| `run_experiments.py` | Runs baseline regime x shock matrix and writes `results/timeseries.csv` and `results/summary.csv`. |
| `visualize.py` | Generates core 300-DPI dashboards and sensitivity heatmaps in `charts/`. |
| `pareto_sweep.py` | 40-run parameter sweep and equity vs. builder-upside frontier. |
| `stress_audit.py` | Adversarial stress tests (capital flight, NIMBY housing blockade, political raid, extreme automation cliff). |
| `real_world_benchmark.py` | Head-to-head comparison against empirically calibrated US, EU, Singapore, and China regimes. |
| `test_simulation.py` | 16 `pytest` checks covering calibration, determinism, numerical stability, and directional claims. |
| `docs/index.html` | Self-contained client-side interactive playground hosted via GitHub Pages. |

## License

MIT
