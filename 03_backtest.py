"""
Example 3 — Historical Backtest
Backtest the fair-value strategy on sample Polymarket resolutions.
"""
import matplotlib.pyplot as plt
from src.backtest import run_backtest
from src.calibration import reliability_diagram, brier_score
import pandas as pd
import numpy as np

results = run_backtest(
    resolutions_csv="data/sample_resolutions.csv",
    edge_threshold=0.05,
    kelly_fraction_param=0.25,
    initial_bankroll=1000.0,
)

print("=" * 40)
print("BACKTEST RESULTS")
print("=" * 40)
print(results.summary())

fig = results.plot()
plt.savefig("backtest_results.png", dpi=150)
plt.show()

# Calibration analysis
probs = results.trades["model_p"].values
outcomes = results.trades["outcome"].values
cal_fig = reliability_diagram(probs, outcomes, title="Model Calibration")
plt.savefig("calibration.png", dpi=150)
plt.show()
