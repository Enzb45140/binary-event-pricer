import numpy as np
from dataclasses import dataclass


@dataclass
class FairValueEstimate:
    mean: float
    std: float
    sources: list[dict]

    def edge(self, market_price: float) -> float:
        return self.mean - market_price

    def is_significant(self, market_price: float, min_edge: float = 0.03, min_sigma: float = 1.5) -> bool:
        edge = self.edge(market_price)
        if self.std == 0:
            return abs(edge) > min_edge
        return abs(edge) > min_edge and abs(edge) / self.std > min_sigma

    def __repr__(self):
        return f"FairValue(mean={self.mean:.4f}, std={self.std:.4f})"


def aggregate_signals(signals: list[dict]) -> FairValueEstimate:
    """
    Combine multiple probability estimates via precision-weighted average.

    Each signal dict must have:
        estimate : float  — probability in (0, 1)
        weight   : float  — relative precision / confidence
        source   : str    — label

    Returns a FairValueEstimate with mean and uncertainty.
    """
    estimates = np.array([s["estimate"] for s in signals])
    weights = np.array([s["weight"] for s in signals], dtype=float)
    weights /= weights.sum()

    mean = float(np.dot(weights, estimates))
    variance = float(np.dot(weights, (estimates - mean) ** 2))

    return FairValueEstimate(mean=mean, std=float(np.sqrt(variance)), sources=signals)


def implied_move_from_spread(
    current_price: float,
    time_to_resolution: float,
    annualised_vol: float = 0.8,
) -> float:
    """
    Estimate expected price range over [0, T] for a binary contract
    using a simplified diffusion model (analogous to BS delta).

    Parameters
    ----------
    current_price : float
        Current market mid price of YES token.
    time_to_resolution : float
        Time to resolution in years.
    annualised_vol : float
        Implied volatility of the underlying event probability.

    Returns
    -------
    float : expected absolute move (1-sigma)
    """
    sigma_t = annualised_vol * np.sqrt(time_to_resolution)
    p = np.clip(current_price, 1e-6, 1 - 1e-6)
    return p * (1 - p) * sigma_t
