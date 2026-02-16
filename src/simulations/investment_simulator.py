"""
Building models and simulations to evaluate investment opportunities.

Monte Carlo and portfolio simulation for crypto asset allocation.
"""

from dataclasses import dataclass
from typing import List, Optional
import numpy as np


@dataclass
class SimulationResult:
    """Results from investment simulation."""
    mean_return: float
    std_return: float
    sharpe_ratio: float
    max_drawdown: float
    var_95: float
    cvar_95: float
    paths: np.ndarray


class MonteCarloSimulator:
    """
    Monte Carlo simulation for crypto asset price paths.
    Uses geometric Brownian motion with optional jump diffusion.
    """

    def __init__(
        self,
        mu: float = 0.15,
        sigma: float = 0.5,
        jump_intensity: float = 0.0,
        jump_mean: float = 0.0,
        jump_std: float = 0.1,
    ):
        self.mu = mu
        self.sigma = sigma
        self.jump_intensity = jump_intensity
        self.jump_mean = jump_mean
        self.jump_std = jump_std

    def simulate(
        self,
        s0: float = 100.0,
        n_paths: int = 10000,
        n_steps: int = 252,
        dt: float = 1/252,
    ) -> np.ndarray:
        """
        Simulate price paths using GBM with optional jumps.
        Returns shape (n_paths, n_steps + 1).
        """
        paths = np.zeros((n_paths, n_steps + 1))
        paths[:, 0] = s0

        for t in range(1, n_steps + 1):
            z = np.random.standard_normal(n_paths)
            drift = (self.mu - 0.5 * self.sigma**2) * dt
            diffusion = self.sigma * np.sqrt(dt)
            paths[:, t] = paths[:, t - 1] * np.exp(drift + diffusion * z)

            if self.jump_intensity > 0:
                jumps = np.random.poisson(self.jump_intensity * dt, n_paths)
                jump_sizes = np.random.normal(
                    self.jump_mean, self.jump_std, n_paths
                )
                paths[:, t] *= np.exp(jumps * jump_sizes)

        return paths

    def evaluate(
        self,
        paths: np.ndarray,
        risk_free_rate: float = 0.05,
    ) -> SimulationResult:
        """Compute risk metrics from simulated paths."""
        returns = np.diff(paths, axis=1) / paths[:, :-1]
        period_returns = (paths[:, -1] / paths[:, 0]) - 1

        mean_ret = np.mean(period_returns)
        std_ret = np.std(period_returns)
        sharpe = (mean_ret - risk_free_rate) / (std_ret + 1e-10) * np.sqrt(252)

        cummax = np.maximum.accumulate(paths, axis=1)
        drawdowns = (paths - cummax) / cummax
        max_dd = np.min(drawdowns)

        var_95 = np.percentile(period_returns, 5)
        cvar_95 = np.mean(period_returns[period_returns <= var_95])

        return SimulationResult(
            mean_return=float(mean_ret),
            std_return=float(std_ret),
            sharpe_ratio=float(sharpe),
            max_drawdown=float(max_dd),
            var_95=float(var_95),
            cvar_95=float(cvar_95),
            paths=paths,
        )


class PortfolioSimulator:
    """
    Multi-asset portfolio simulation with correlation.
    """

    def __init__(
        self,
        expected_returns: np.ndarray,
        cov_matrix: np.ndarray,
    ):
        self.expected_returns = np.array(expected_returns)
        self.cov_matrix = np.array(cov_matrix)

    def simulate_returns(
        self,
        n_simulations: int = 10000,
        horizon: int = 252,
    ) -> np.ndarray:
        """Simulate portfolio returns over horizon."""
        n_assets = len(self.expected_returns)
        cov = np.array(self.cov_matrix, dtype=np.float64)
        cov = (cov + cov.T) / 2 + np.eye(n_assets) * 1e-4
        daily_mu = self.expected_returns / 252
        daily_cov = cov / 252

        returns = np.zeros((n_simulations, horizon, n_assets))
        for t in range(horizon):
            returns[:, t, :] = np.random.multivariate_normal(
                daily_mu, daily_cov, size=n_simulations
            )
        return np.clip(returns, -0.5, 0.5)

    def portfolio_metrics(
        self,
        weights: np.ndarray,
        returns: np.ndarray,
        risk_free_rate: float = 0.05,
    ) -> dict:
        """Compute portfolio metrics for given weights."""
        port_returns = np.sum(returns * weights, axis=2)
        port_returns = np.clip(port_returns, -0.15, 0.15)
        total_returns = np.prod(1 + port_returns, axis=1) - 1
        total_returns = np.nan_to_num(total_returns, nan=0.0, posinf=0.0, neginf=0.0)
        total_returns = np.clip(total_returns, -0.99, 5.0)

        mean_ret = float(np.mean(total_returns))
        std_ret = float(np.std(total_returns))
        sharpe = (mean_ret - risk_free_rate) / (std_ret + 1e-10) * np.sqrt(252)

        cum_returns = np.cumprod(1 + port_returns, axis=1)
        cummax = np.maximum.accumulate(cum_returns, axis=1)
        drawdowns = (cum_returns - cummax) / cummax
        max_dd = np.min(drawdowns)

        return {
            "mean_return": mean_ret,
            "volatility": std_ret,
            "sharpe_ratio": sharpe,
            "max_drawdown": max_dd,
        }
