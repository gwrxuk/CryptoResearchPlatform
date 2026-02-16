"""Designing and parameterizing trading systems."""

from .strategies import (
    TradingStrategy,
    MovingAverageCrossover,
    MeanReversion,
    MomentumStrategy,
)
from .backtester import Backtester, BacktestResult

__all__ = [
    "TradingStrategy",
    "MovingAverageCrossover",
    "MeanReversion",
    "MomentumStrategy",
    "Backtester",
    "BacktestResult",
]
