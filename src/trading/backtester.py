"""
Backtesting framework for trading strategies.
"""

from dataclasses import dataclass
from typing import List
import numpy as np

from .strategies import TradingStrategy


@dataclass
class BacktestResult:
    """Results from backtest run."""
    total_return: float
    sharpe_ratio: float
    max_drawdown: float
    num_trades: int
    win_rate: float
    equity_curve: np.ndarray


class Backtester:
    """
    Backtest trading strategies on historical price data.
    """

    def __init__(
        self,
        strategy: TradingStrategy,
        initial_capital: float = 100000.0,
        commission_pct: float = 0.001,
    ):
        self.strategy = strategy
        self.initial_capital = initial_capital
        self.commission_pct = commission_pct

    def run(self, prices: np.ndarray) -> BacktestResult:
        """
        Run backtest on price series.
        prices: array of closing prices
        """
        n = len(prices)
        equity = np.zeros(n)
        equity[0] = self.initial_capital
        position = 0
        entry_price = 0.0
        entry_equity = self.initial_capital
        trades: List[dict] = []

        for i in range(1, n):
            signal = self.strategy.signal(prices, i)

            if position == 0 and signal != 0:
                position = signal
                entry_price = prices[i]
                entry_equity = equity[i - 1]
                commission = equity[i - 1] * self.commission_pct
                equity[i] = equity[i - 1] - commission
            elif position != 0 and (signal == 0 or signal != position):
                pnl_pct = (prices[i] - entry_price) / entry_price * position
                pnl = entry_equity * pnl_pct * self.strategy.params.position_size
                commission = equity[i - 1] * self.commission_pct * 2
                equity[i] = equity[i - 1] + pnl - commission
                trades.append({"pnl": pnl - commission, "win": pnl > 0})
                position = 0
            else:
                if position != 0:
                    pnl_pct = (prices[i] - entry_price) / entry_price * position
                    unrealized = entry_equity * pnl_pct * self.strategy.params.position_size
                    equity[i] = entry_equity + unrealized
                else:
                    equity[i] = equity[i - 1]

        total_return = (equity[-1] / self.initial_capital) - 1
        returns = np.diff(equity) / equity[:-1]
        sharpe = (
            np.mean(returns) / (np.std(returns) + 1e-10) * np.sqrt(252)
            if len(returns) > 0
            else 0
        )
        cummax = np.maximum.accumulate(equity)
        drawdowns = (equity - cummax) / cummax
        max_dd = np.min(drawdowns)
        win_rate = (
            np.mean([t["win"] for t in trades]) if trades else 0
        )

        return BacktestResult(
            total_return=float(total_return),
            sharpe_ratio=float(sharpe),
            max_drawdown=float(max_dd),
            num_trades=len(trades),
            win_rate=float(win_rate),
            equity_curve=equity,
        )
