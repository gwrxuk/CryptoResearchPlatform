#!/usr/bin/env python3
"""
Crypto Economics & Trading Research Platform

Features:
- Designing novel mechanisms and incentive schemes
- Building models and simulations for investment evaluation
- Designing and parameterizing trading systems
- Optimizing parameters for production applications
- Economics program design
"""

import click
import numpy as np
from pathlib import Path


@click.group()
def cli():
    """Crypto Economics & Trading Research Platform"""
    pass


@cli.command()
@click.option("--output", "-o", type=click.Path(), default="outputs/mechanisms")
def run_mechanisms(output: str):
    """Run incentive mechanism design examples."""
    from src.mechanisms import StakingIncentiveModel, LiquidityIncentiveModel, TokenVestingModel
    from src.mechanisms.incentive_schemes import IncentiveParams

    Path(output).mkdir(parents=True, exist_ok=True)

    # Staking model
    params = IncentiveParams(
        base_apr=5.0, max_apr=20.0, decay_rate=0.5,
        min_stake=1000, max_stake=1000000
    )
    staking = StakingIncentiveModel(params)
    apr = staking.calculate_apr(total_staked=500000, individual_stake=10000)
    rewards = staking.expected_rewards(500000, 10000, 365)
    click.echo(f"Staking APR: {apr:.2f}%, Expected 1yr rewards: {rewards:.2f}")

    # Liquidity rewards
    lp = LiquidityIncentiveModel(total_reward_pool=100000)
    rewards = lp.distribute_rewards(
        np.array([1000, 2000, 500]),
        np.array([50000, 100000, 25000])
    )
    click.echo(f"LP rewards: {rewards}")

    # Vesting schedule
    vesting = TokenVestingModel(1_000_000, cliff_months=12, vesting_months=48)
    schedule = vesting.schedule(60)
    click.echo(f"Vesting at month 24: {schedule[24]:.0f} tokens")
    click.echo(f"Incentive mechanisms demo complete. Output: {output}")


@cli.command()
@click.option("--paths", default=5000)
@click.option("--steps", default=252)
@click.option("--output", "-o", type=click.Path(), default="outputs/simulations")
def run_simulations(paths: int, steps: int, output: str):
    """Run investment simulation models."""
    from src.simulations import MonteCarloSimulator, PortfolioSimulator

    Path(output).mkdir(parents=True, exist_ok=True)

    # Monte Carlo
    sim = MonteCarloSimulator(mu=0.15, sigma=0.5)
    price_paths = sim.simulate(s0=100, n_paths=paths, n_steps=steps)
    result = sim.evaluate(price_paths)
    click.echo(f"Simulation: Sharpe={result.sharpe_ratio:.2f}, "
               f"MaxDD={result.max_drawdown:.1%}, VaR95={result.var_95:.1%}")

    # Portfolio simulation (annual returns and cov)
    returns = np.array([0.20, 0.15, 0.10])
    cov = np.array([[0.04, 0.015, 0.01], [0.015, 0.03, 0.01], [0.01, 0.01, 0.025]])
    port_sim = PortfolioSimulator(returns, cov)
    port_returns = port_sim.simulate_returns(n_simulations=paths, horizon=steps)
    weights = np.array([0.4, 0.35, 0.25])
    metrics = port_sim.portfolio_metrics(weights, port_returns)
    click.echo(f"Portfolio: Sharpe={metrics['sharpe_ratio']:.2f}, "
               f"Vol={metrics['volatility']:.2%}")
    click.echo(f"Simulation demo complete. Output: {output}")


@cli.command()
@click.option("--strategy", type=click.Choice(["ma", "meanrev", "momentum"]), default="ma")
@click.option("--output", "-o", type=click.Path(), default="outputs/trading")
def run_trading(strategy: str, output: str):
    """Run trading strategy backtest."""
    from src.trading import MovingAverageCrossover, MeanReversion, MomentumStrategy, Backtester

    Path(output).mkdir(parents=True, exist_ok=True)

    # Generate sample price data
    np.random.seed(42)
    returns = np.random.randn(500) * 0.02 + 0.0005
    prices = 100 * np.cumprod(1 + returns)

    strategies = {
        "ma": MovingAverageCrossover(fast_period=10, slow_period=30),
        "meanrev": MeanReversion(lookback=20, entry_z=2.0),
        "momentum": MomentumStrategy(lookback=20, threshold=0.02),
    }
    strat = strategies[strategy]
    backtester = Backtester(strat)
    result = backtester.run(prices)

    click.echo(f"Strategy: {strategy}")
    click.echo(f"Total return: {result.total_return:.2%}")
    click.echo(f"Sharpe ratio: {result.sharpe_ratio:.2f}")
    click.echo(f"Max drawdown: {result.max_drawdown:.1%}")
    click.echo(f"Trades: {result.num_trades}, Win rate: {result.win_rate:.1%}")
    click.echo(f"Trading demo complete. Output: {output}")


@cli.command()
@click.option("--trials", default=30)
@click.option("--output", "-o", type=click.Path(), default="outputs/optimization")
def run_optimization(trials: int, output: str):
    """Run parameter optimization."""
    from src.trading import MovingAverageCrossover, Backtester
    from src.optimization import optimize_strategy

    Path(output).mkdir(parents=True, exist_ok=True)

    np.random.seed(42)
    returns = np.random.randn(500) * 0.02 + 0.0005
    prices = 100 * np.cumprod(1 + returns)

    def strategy_factory(fast_period: int, slow_period: int):
        return MovingAverageCrossover(fast_period=fast_period, slow_period=slow_period)

    result = optimize_strategy(
        strategy_factory=strategy_factory,
        prices=prices,
        param_space={
            "fast_period": (5, 20),
            "slow_period": (20, 50),
        },
        n_trials=trials,
    )

    click.echo(f"Best params: {result.best_params}")
    click.echo(f"Best Sharpe: {result.best_value:.2f}")
    click.echo(f"Trials: {result.n_trials}")
    click.echo(f"Optimization complete. Output: {output}")


@cli.command()
@click.option("--output", "-o", type=click.Path(), default="outputs/economics")
def run_economics(output: str):
    """Run economics program design examples."""
    from src.economics import EconomicsProgram, TokenEconomics, ProtocolRevenueModel

    Path(output).mkdir(parents=True, exist_ok=True)

    # Economics program
    program = EconomicsProgram(total_supply=1_000_000_000)
    program.add_allocation("Team", 20, vesting_months=48, cliff_months=12)
    program.add_allocation("Community", 40, vesting_months=36, cliff_months=6)
    program.add_allocation("Investors", 15, vesting_months=24, cliff_months=6)

    circ_24 = program.circulating_supply_at_month(24)
    click.echo(f"Circulating supply at month 24: {circ_24:,.0f}")

    # Token economics
    token = TokenEconomics(max_supply=1e9, initial_supply=200e6, burn_rate=0.01)
    fdv = token.implied_fdv(price=1.0, circulating=200e6)
    click.echo(f"FDV at $1: ${fdv:,.0f}")

    # Revenue model
    revenue = ProtocolRevenueModel()
    rev = revenue.revenue_from_volume(5_000_000)
    click.echo(f"Revenue from $5M volume: ${rev:,.2f}")
    click.echo(f"Economics demo complete. Output: {output}")


@cli.command()
def demo():
    """Run full platform demo (all features)."""
    click.echo("=== Crypto Economics & Trading Research Platform ===\n")

    ctx = click.get_current_context()
    ctx.invoke(run_mechanisms)
    click.echo("")
    ctx.invoke(run_simulations, paths=2000, steps=252)
    click.echo("")
    ctx.invoke(run_trading, strategy="ma")
    click.echo("")
    ctx.invoke(run_optimization, trials=20)
    click.echo("")
    ctx.invoke(run_economics)

    click.echo("\n=== Demo complete ===")


if __name__ == "__main__":
    cli()
