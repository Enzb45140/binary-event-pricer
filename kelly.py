import numpy as np


def kelly_fraction(p_model: float, p_market: float, fractional: float = 0.25) -> float:
    """
    Kelly criterion for a binary bet at market odds.

    Equivalent to: f* = edge / (1 - p_market)
    where edge = p_model - p_market.

    Parameters
    ----------
    p_model : float
        Model fair value (true probability estimate).
    p_market : float
        Market price (implied probability of YES).
    fractional : float
        Fractional Kelly multiplier (0.25 = quarter Kelly).

    Returns
    -------
    float : fraction of bankroll to bet (positive = long YES, negative = short YES)
    """
    edge = p_model - p_market
    if abs(edge) < 1e-6:
        return 0.0

    if edge > 0:
        odds = (1 - p_market) / p_market
        f = edge / (1 - p_market)
    else:
        odds = p_market / (1 - p_market)
        f = -abs(edge) / p_market

    return float(np.clip(f * fractional, -0.5, 0.5))


def position_size(bankroll: float, p_model: float, p_market: float, fractional: float = 0.25) -> float:
    """Dollar position size given bankroll and Kelly fraction."""
    f = kelly_fraction(p_model, p_market, fractional)
    return bankroll * abs(f)
