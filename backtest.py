import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dataclasses import dataclass
from src.kelly import kelly_fraction


@dataclass
class BacktestResults:
    trades: pd.DataFrame
    equity_curve: pd.Series
    total_return: float
    sharpe: float
    win_rate: float
    avg_edge: float
    n_trades: int
    brier_score: float

    def summary(self) -> str:
        return (
            f"Trades      : {self.n_trades}\n"
            f"Total return: {self.total_return:+.1%}\n"
            f"Sharpe      : {self.sharpe:.2f}\n"
            f"Win rate    : {self.win_rate:.1%}\n"
            f"Avg edge    : {self.avg_edge:+.4f}\n"
            f"Brier score : {self.brier_score:.4f}"
        )

    def plot(self):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))

        self.equity_curve.plot(ax=axes[0, 0], title="Equity Curve", color="#2196F3")
        axes[0, 0].set_ylabel("Portfolio Value")
        axes[0, 0].grid(True, alpha=0.3)

        self.trades["edge"].hist(ax=axes[0, 1], bins=30, color="#4CAF50", edgecolor="white")
        axes[0, 1].set_title("Edge Distribution")
        axes[0, 1].axvline(0, color="red", linestyle="--")

        wins = self.trades["pnl"].apply(lambda x: "Win" if x > 0 else "Loss").value_counts()
        wins.plot(kind="bar", ax=axes[1, 0], color=["#4CAF50", "#F44336"])
        axes[1, 0].set_title("Win / Loss")

        self.trades["model_p"].plot(
            ax=axes[1, 1], label="Model", alpha=0.7, color="#2196F3"
        )
        self.trades["market_p"].plot(
            ax=axes[1, 1], label="Market", alpha=0.7, color="#FF9800"
        )
        axes[1, 1].set_title("Model vs Market Price")
        axes[1, 1].legend()

        plt.tight_layout()
        return fig


def run_backtest(
    resolutions_csv: str,
    edge_threshold: float = 0.04,
    kelly_fraction_param: float = 0.25,
    initial_bankroll: float = 1000.0,
) -> BacktestResults:
    """
    Backtest a Bayesian fair-value strategy against historical resolutions.

    CSV must have columns:
        market_p   : float  — market price at entry
        model_p    : float  — model fair value at entry
        outcome    : int    — 1 if YES resolved, 0 if NO
        date       : str    — resolution date (optional)

    Parameters
    ----------
    edge_threshold : float
        Minimum |model_p - market_p| to enter a trade.
    kelly_fraction_param : float
        Fractional Kelly multiplier.
    initial_bankroll : float
        Starting portfolio value.
    """
    df = pd.read_csv(resolutions_csv)
    required = {"market_p", "model_p", "outcome"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {required}")

    df["edge"] = df["model_p"] - df["market_p"]
    df = df[df["edge"].abs() >= edge_threshold].copy()

    bankroll = initial_bankroll
    equity = [bankroll]
    pnls = []

    for _, row in df.iterrows():
        f = kelly_fraction(row["model_p"], row["market_p"], kelly_fraction_param)
        bet = bankroll * abs(f)
        long_yes = f > 0

        if long_yes:
            pnl = bet * (row["outcome"] - row["market_p"]) / row["market_p"]
        else:
            pnl = bet * ((1 - row["outcome"]) - (1 - row["market_p"])) / (1 - row["market_p"])

        bankroll += pnl
        pnls.append(pnl)
        equity.append(bankroll)

    df = df.head(len(pnls)).copy()
    df["pnl"] = pnls

    equity_series = pd.Series(equity, name="equity")
    returns = equity_series.pct_change().dropna()
    sharpe = (returns.mean() / returns.std() * np.sqrt(252)) if returns.std() > 0 else 0.0
    brier = float(np.mean((df["model_p"] - df["outcome"]) ** 2))

    return BacktestResults(
        trades=df,
        equity_curve=equity_series,
        total_return=(bankroll / initial_bankroll) - 1,
        sharpe=sharpe,
        win_rate=(df["pnl"] > 0).mean(),
        avg_edge=df["edge"].mean(),
        n_trades=len(df),
        brier_score=brier,
    )
