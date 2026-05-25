"""
Example 1 — Bayesian Updating on a Fed Rate Cut Market
Demonstrates how the posterior shifts as new signals arrive.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from src.bayesian import BayesianBinaryPricer

pricer = BayesianBinaryPricer(prior=0.20, prior_strength=10)
market_price = 0.18

signals = [
    (0.28, 5.0,  "Goldman macro model"),
    (0.35, 8.0,  "Fed futures implied probability"),
    (0.22, 3.0,  "Analyst consensus"),
    (0.40, 6.0,  "CPI surprise"),
]

print(f"{'Source':<30} {'Signal':>8} {'Posterior':>10} {'Edge':>8} {'90% CI'}")
print("-" * 70)

estimates = [pricer.estimate]
for source, signal, weight in signals:
    pricer.update(signal=signal, signal_strength=weight, source=source)
    lo, hi = pricer.credible_interval(0.90)
    edge = pricer.edge(market_price)
    print(f"{source:<30} {signal:>8.3f} {pricer.estimate:>10.4f} {edge:>+8.4f}  [{lo:.3f}, {hi:.3f}]")
    estimates.append(pricer.estimate)

print(f"\nFinal: {pricer}")
print(f"Kelly fraction (25%): {pricer.estimate - market_price:.4f} raw edge")

# Plot posterior evolution
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(range(len(estimates)), estimates, "o-", color="#2196F3", label="Posterior mean")
axes[0].axhline(market_price, color="red", linestyle="--", label=f"Market price {market_price:.2f}")
axes[0].set_xticks(range(len(estimates)))
axes[0].set_xticklabels(["Prior"] + [s[2].split()[0] for s in signals], rotation=20)
axes[0].set_ylabel("Probability estimate")
axes[0].set_title("Posterior evolution")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

x = np.linspace(0, 1, 500)
final_dist = stats.beta(pricer._alpha, pricer._beta)
axes[1].plot(x, final_dist.pdf(x), color="#2196F3", lw=2, label="Posterior distribution")
axes[1].axvline(pricer.estimate, color="#2196F3", linestyle="--", alpha=0.7, label=f"Mean={pricer.estimate:.3f}")
axes[1].axvline(market_price, color="red", linestyle="--", label=f"Market={market_price:.3f}")
lo, hi = pricer.credible_interval(0.90)
axes[1].axvspan(lo, hi, alpha=0.15, color="#2196F3", label="90% CI")
axes[1].set_xlabel("Probability")
axes[1].set_title("Final posterior")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("posterior_evolution.png", dpi=150)
plt.show()
