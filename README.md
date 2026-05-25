# Binary Event Pricer

A quantitative framework for estimating fair value on binary event contracts (prediction markets, binary options) using Bayesian inference, base rate calibration, and market microstructure signals.

## Motivation

A binary event contract pays $1 if the event resolves YES, $0 otherwise. Its fair price equals the true probability of YES. This library provides tools to:

1. **Estimate fair value** from base rates, fundamentals, and signals
2. **Update beliefs in real time** via Bayesian inference as new information arrives
3. **Detect mispricings** by comparing model fair value to market mid price
4. **Backtest strategies** on historical Polymarket resolution data

The framework draws directly from options theory: a binary option's fair value equals the risk-neutral probability of expiry in-the-money — structurally identical to a prediction market price. The same no-arbitrage intuitions apply.

## Approach

```
Prior probability (base rates / historical frequencies)
    ↓
Bayesian update (news, polls, market signals)
    ↓
Fair value estimate with confidence interval
    ↓
Compare to market mid → identify edge
    ↓
Kelly-sized position if edge > threshold
```

## Stack

```
Python 3.10+
numpy / scipy      # Statistical inference
pandas             # Data handling and backtesting
matplotlib         # Visualisation
```

## Usage

### Bayesian updater

```python
from src.bayesian import BayesianBinaryPricer

pricer = BayesianBinaryPricer(prior=0.25, prior_strength=10)
pricer.update(signal=0.35, signal_strength=5)   # poll result
pricer.update(signal=0.40, signal_strength=8)   # market signal
print(pricer.estimate)     # posterior mean
print(pricer.credible_interval(0.90))
```

### Fair value from multiple sources

```python
from src.fair_value import aggregate_signals

fair_value = aggregate_signals([
    {"estimate": 0.22, "weight": 10.0, "source": "base_rate"},
    {"estimate": 0.30, "weight": 5.0,  "source": "polls"},
    {"estimate": 0.28, "weight": 8.0,  "source": "market_implied"},
])
print(fair_value.mean, fair_value.std)
```

### Backtest

```python
from src.backtest import run_backtest

results = run_backtest(
    resolutions_csv="data/polymarket_resolutions.csv",
    edge_threshold=0.05,
    kelly_fraction=0.25,
)
print(results.summary())
```

## Project structure

```
binary-event-pricer/
├── src/
│   ├── bayesian.py       # Beta-Binomial Bayesian updater
│   ├── fair_value.py     # Multi-source signal aggregation
│   ├── kelly.py          # Kelly criterion position sizing
│   ├── backtest.py       # Historical resolution backtester
│   └── calibration.py   # Probability calibration tools
├── examples/
│   ├── 01_bayesian_update.py
│   ├── 02_fair_value_aggregation.py
│   └── 03_backtest.py
├── data/
│   └── sample_resolutions.csv
├── requirements.txt
└── README.md
```

## Key concepts

**Beta-Binomial model** — The prior on a binary event probability is modelled as a Beta distribution, parameterised by pseudo-observations (α, β). Each new signal updates (α, β) analytically. The posterior mean is α/(α+β).

**Signal weighting** — Sources are combined via precision-weighted averaging. A source with high historical accuracy or low variance gets higher weight.

**Kelly sizing** — Given edge `e = p_model - p_market` and odds `b = (1 - p_market) / p_market`, the Kelly fraction is `f* = e / (1 - p_market)`, scaled by a fractional Kelly parameter.

**Calibration** — A well-calibrated model should produce ECE (Expected Calibration Error) close to zero. The calibration module provides reliability diagrams and Brier scores.
