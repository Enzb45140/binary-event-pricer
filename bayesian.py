import numpy as np
from scipy import stats
from dataclasses import dataclass, field


@dataclass
class BayesianBinaryPricer:
    """
    Beta-Binomial Bayesian updater for binary event probability estimation.

    The prior is parameterised as Beta(alpha, beta), equivalent to having
    observed (alpha - 1) YES and (beta - 1) NO outcomes.

    Parameters
    ----------
    prior : float
        Prior probability estimate in (0, 1).
    prior_strength : float
        Effective sample size of the prior. Higher = stronger prior.
    """
    prior: float
    prior_strength: float = 10.0
    _alpha: float = field(init=False)
    _beta: float = field(init=False)
    _history: list = field(default_factory=list, init=False)

    def __post_init__(self):
        assert 0 < self.prior < 1, "prior must be in (0, 1)"
        self._alpha = self.prior * self.prior_strength
        self._beta = (1 - self.prior) * self.prior_strength

    def update(self, signal: float, signal_strength: float = 1.0, source: str = ""):
        """
        Update the posterior with a new signal.

        Parameters
        ----------
        signal : float
            New probability estimate from a source, in (0, 1).
        signal_strength : float
            Effective sample size contributed by this signal.
        source : str
            Label for this signal (for logging).
        """
        assert 0 < signal < 1
        delta_alpha = signal * signal_strength
        delta_beta = (1 - signal) * signal_strength
        self._alpha += delta_alpha
        self._beta += delta_beta
        self._history.append({"source": source, "signal": signal, "weight": signal_strength})

    def update_with_outcome(self, yes: bool):
        """Hard update from an observed outcome (e.g. resolved market)."""
        if yes:
            self._alpha += 1
        else:
            self._beta += 1

    @property
    def estimate(self) -> float:
        return self._alpha / (self._alpha + self._beta)

    @property
    def variance(self) -> float:
        a, b = self._alpha, self._beta
        n = a + b
        return (a * b) / (n ** 2 * (n + 1))

    @property
    def std(self) -> float:
        return np.sqrt(self.variance)

    def credible_interval(self, level: float = 0.90) -> tuple[float, float]:
        dist = stats.beta(self._alpha, self._beta)
        lo = (1 - level) / 2
        return dist.ppf(lo), dist.ppf(1 - lo)

    def edge(self, market_price: float) -> float:
        """Model edge: positive means model thinks YES is underpriced."""
        return self.estimate - market_price

    def __repr__(self):
        lo, hi = self.credible_interval()
        return (
            f"BayesianBinaryPricer(p={self.estimate:.4f}, "
            f"std={self.std:.4f}, 90%CI=[{lo:.3f}, {hi:.3f}], "
            f"n_updates={len(self._history)})"
        )
