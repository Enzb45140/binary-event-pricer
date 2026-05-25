import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def brier_score(probabilities: np.ndarray, outcomes: np.ndarray) -> float:
    return float(np.mean((probabilities - outcomes) ** 2))


def expected_calibration_error(
    probabilities: np.ndarray,
    outcomes: np.ndarray,
    n_bins: int = 10,
) -> float:
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(probabilities)
    for i in range(n_bins):
        mask = (probabilities >= bins[i]) & (probabilities < bins[i + 1])
        if mask.sum() == 0:
            continue
        avg_confidence = probabilities[mask].mean()
        avg_accuracy = outcomes[mask].mean()
        ece += mask.sum() / n * abs(avg_confidence - avg_accuracy)
    return ece


def reliability_diagram(
    probabilities: np.ndarray,
    outcomes: np.ndarray,
    n_bins: int = 10,
    title: str = "Calibration",
):
    bins = np.linspace(0, 1, n_bins + 1)
    bin_centers, avg_outcomes = [], []

    for i in range(n_bins):
        mask = (probabilities >= bins[i]) & (probabilities < bins[i + 1])
        if mask.sum() == 0:
            continue
        bin_centers.append(probabilities[mask].mean())
        avg_outcomes.append(outcomes[mask].mean())

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax.scatter(bin_centers, avg_outcomes, s=60, color="#2196F3", label="Model")
    ax.plot(bin_centers, avg_outcomes, color="#2196F3", alpha=0.6)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    ece = expected_calibration_error(probabilities, outcomes, n_bins)
    brier = brier_score(probabilities, outcomes)
    ax.text(0.05, 0.9, f"ECE={ece:.4f}  Brier={brier:.4f}", transform=ax.transAxes, fontsize=9)
    return fig
