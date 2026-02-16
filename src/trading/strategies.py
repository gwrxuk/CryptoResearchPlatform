"""
Designing and parameterizing trading systems.

Configurable strategy classes with tunable parameters.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class StrategyParams:
    """Base parameters for trading strategies."""
    position_size: float = 1.0
    stop_loss_pct: Optional[float] = None
    take_profit_pct: Optional[float] = None


class TradingStrategy(ABC):
    """Abstract base for trading strategies."""

    @abstractmethod
    def signal(self, prices: np.ndarray, idx: int) -> int:
        """
        Generate signal: 1 = long, -1 = short, 0 = neutral.
        """
        pass

    @abstractmethod
    def get_params(self) -> dict:
        """Return strategy parameters for optimization."""
        pass


class MovingAverageCrossover(TradingStrategy):
    """
    Dual moving average crossover strategy.
    Parameters: fast_period, slow_period
    """

    def __init__(
        self,
        fast_period: int = 10,
        slow_period: int = 30,
        params: Optional[StrategyParams] = None,
    ):
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.params = params or StrategyParams()

    def signal(self, prices: np.ndarray, idx: int) -> int:
        if idx < self.slow_period:
            return 0

        fast_ma = np.mean(prices[idx - self.fast_period:idx])
        slow_ma = np.mean(prices[idx - self.slow_period:idx])

        if fast_ma > slow_ma:
            return 1
        elif fast_ma < slow_ma:
            return -1
        return 0

    def get_params(self) -> dict:
        return {
            "fast_period": self.fast_period,
            "slow_period": self.slow_period,
        }


class MeanReversion(TradingStrategy):
    """
    Mean reversion strategy using z-score of price vs moving average.
    Parameters: lookback, entry_z, exit_z
    """

    def __init__(
        self,
        lookback: int = 20,
        entry_z: float = 2.0,
        exit_z: float = 0.5,
        params: Optional[StrategyParams] = None,
    ):
        self.lookback = lookback
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.params = params or StrategyParams()

    def signal(self, prices: np.ndarray, idx: int) -> int:
        if idx < self.lookback:
            return 0

        window = prices[idx - self.lookback:idx]
        mean = np.mean(window)
        std = np.std(window) + 1e-10
        z = (prices[idx] - mean) / std

        if z > self.entry_z:
            return -1
        elif z < -self.entry_z:
            return 1
        return 0

    def get_params(self) -> dict:
        return {
            "lookback": self.lookback,
            "entry_z": self.entry_z,
            "exit_z": self.exit_z,
        }


class MomentumStrategy(TradingStrategy):
    """
    Momentum strategy: buy when price above N-day high, sell when below N-day low.
    Parameters: lookback, threshold
    """

    def __init__(
        self,
        lookback: int = 20,
        threshold: float = 0.02,
        params: Optional[StrategyParams] = None,
    ):
        self.lookback = lookback
        self.threshold = threshold
        self.params = params or StrategyParams()

    def signal(self, prices: np.ndarray, idx: int) -> int:
        if idx < self.lookback:
            return 0

        window = prices[idx - self.lookback:idx]
        high = np.max(window)
        low = np.min(window)
        current = prices[idx]

        if current >= high * (1 - self.threshold):
            return 1
        elif current <= low * (1 + self.threshold):
            return -1
        return 0

    def get_params(self) -> dict:
        return {
            "lookback": self.lookback,
            "threshold": self.threshold,
        }
