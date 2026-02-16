"""
Optimizing parameters for production applications.

Uses Optuna for hyperparameter optimization of strategies and mechanisms.
"""

from dataclasses import dataclass
from typing import Callable, Dict, Any, Optional
import numpy as np

try:
    import optuna
    from optuna.samplers import TPESampler
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False


@dataclass
class OptimizationResult:
    """Result from parameter optimization."""
    best_params: Dict[str, Any]
    best_value: float
    n_trials: int
    history: list


class ParameterOptimizer:
    """
    Generic parameter optimizer using Optuna.
    """

    def __init__(
        self,
        objective_fn: Callable[[Dict[str, Any]], float],
        param_space: Dict[str, tuple],
        direction: str = "maximize",
        n_trials: int = 100,
    ):
        if not OPTUNA_AVAILABLE:
            raise ImportError("Optuna is required. Install with: pip install optuna")

        self.objective_fn = objective_fn
        self.param_space = param_space
        self.direction = direction
        self.n_trials = n_trials

    def _create_objective(self):
        def objective(trial):
            params = {}
            for name, space in self.param_space.items():
                if len(space) == 2:
                    low, high = space
                    if isinstance(low, int) and isinstance(high, int):
                        params[name] = trial.suggest_int(name, low, high)
                    else:
                        params[name] = trial.suggest_float(name, low, high)
                elif len(space) == 3:
                    low, high, log = space
                    params[name] = trial.suggest_float(name, low, high, log=log)
            return self.objective_fn(params)

        return objective

    def run(self) -> OptimizationResult:
        """Execute optimization."""
        sampler = TPESampler(seed=42, n_startup_trials=10)
        study = optuna.create_study(direction=self.direction, sampler=sampler)
        study.optimize(self._create_objective(), n_trials=self.n_trials)

        history = [
            (t.params, t.value)
            for t in study.trials
            if t.value is not None
        ]

        return OptimizationResult(
            best_params=study.best_params,
            best_value=study.best_value,
            n_trials=len(study.trials),
            history=history,
        )


def optimize_strategy(
    strategy_factory: Callable,
    prices: np.ndarray,
    param_space: Dict[str, tuple],
    n_trials: int = 50,
) -> OptimizationResult:
    """
    Optimize trading strategy parameters via backtesting.
    """
    from ..trading import Backtester

    def objective(params):
        strategy = strategy_factory(**params)
        backtester = Backtester(strategy)
        result = backtester.run(prices)
        return result.sharpe_ratio

    optimizer = ParameterOptimizer(
        objective_fn=objective,
        param_space=param_space,
        direction="maximize",
        n_trials=n_trials,
    )
    return optimizer.run()


def optimize_incentive(
    incentive_fn: Callable[[Dict[str, Any]], float],
    param_space: Dict[str, tuple],
    n_trials: int = 50,
    direction: str = "maximize",
) -> OptimizationResult:
    """
    Optimize incentive mechanism parameters.
    """
    optimizer = ParameterOptimizer(
        objective_fn=incentive_fn,
        param_space=param_space,
        direction=direction,
        n_trials=n_trials,
    )
    return optimizer.run()
