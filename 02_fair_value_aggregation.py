"""
Example 2 — Multi-Source Fair Value Aggregation
Combining base rates, fundamental signals, and market-implied probabilities.
"""
from src.fair_value import aggregate_signals, implied_move_from_spread
from src.kelly import kelly_fraction, position_size

market_price = 0.22

signals = [
    {"estimate": 0.18, "weight": 10.0, "source": "base_rate_historical"},
    {"estimate": 0.30, "weight": 6.0,  "source": "fed_futures_implied"},
    {"estimate": 0.28, "weight": 5.0,  "source": "economist_consensus"},
    {"estimate": 0.35, "weight": 4.0,  "source": "cpi_surprise_model"},
]

fv = aggregate_signals(signals)
print(f"Fair value : {fv.mean:.4f} ± {fv.std:.4f}")
print(f"Market     : {market_price:.4f}")
print(f"Edge       : {fv.edge(market_price):+.4f}")
print(f"Significant: {fv.is_significant(market_price, min_edge=0.03)}")

bankroll = 1000.0
f = kelly_fraction(fv.mean, market_price, fractional=0.25)
size = position_size(bankroll, fv.mean, market_price, fractional=0.25)
direction = "LONG YES" if f > 0 else "SHORT YES"
print(f"\nKelly fraction : {f:+.4f} → {direction}")
print(f"Position size  : ${size:.2f} (bankroll: ${bankroll:.0f})")

# Expected move
time_to_resolution = 30 / 365
move = implied_move_from_spread(market_price, time_to_resolution)
print(f"\nExpected 1-sigma move over 30 days: ±{move:.4f}")
