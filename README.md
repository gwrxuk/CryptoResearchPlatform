# Crypto Economics & Trading Research Platform

A Docker-based research platform for blockchain/cryptocurrency economics, covering mechanism design, investment simulation, trading systems, parameter optimization, and economics program design.

## Features

| Feature | Description |
|---------|-------------|
| **Mechanism Design** | Novel incentive schemes: staking, liquidity provision, token vesting |
| **Investment Simulation** | Monte Carlo and portfolio simulations for investment evaluation |
| **Trading Systems** | Parameterized strategies: MA crossover, mean reversion, momentum |
| **Parameter Optimization** | Optuna-based optimization for production-ready parameters |
| **Economics Programs** | Token economics, protocol revenue, allocation design |

## Quick Start

### Build and Run with Docker

```bash
# Build the image
docker compose build

# Run full demo (all features)
docker compose run --rm crypto-research python main.py demo

# Or run individual modules
docker compose run --rm crypto-research python main.py run-mechanisms
docker compose run --rm crypto-research python main.py run-simulations
docker compose run --rm crypto-research python main.py run-trading --strategy ma
docker compose run --rm crypto-research python main.py run-optimization --trials 50
docker compose run --rm crypto-research python main.py run-economics
```

### Interactive Jupyter Notebook

```bash
docker compose --profile jupyter up
# Open http://localhost:8888 and use the token from logs
```

## Project Structure

```
parameter/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── main.py                 # CLI entry point
├── config/
│   └── default.yaml       # Default configuration
├── src/
│   ├── mechanisms/        # Incentive scheme design
│   │   └── incentive_schemes.py
│   ├── simulations/       # Investment models
│   │   └── investment_simulator.py
│   ├── trading/           # Trading strategies & backtesting
│   │   ├── strategies.py
│   │   └── backtester.py
│   ├── optimization/      # Parameter optimization
│   │   └── parameter_optimizer.py
│   └── economics/         # Economics program design
│       └── program_design.py
├── outputs/               # Generated outputs (mounted)
├── data/                  # Data files (mounted)
└── logs/                  # Log files (mounted)
```

## CLI Reference

```bash
python main.py --help
python main.py demo                    # Run all demos
python main.py run-mechanisms          # Incentive schemes
python main.py run-simulations         # Monte Carlo & portfolio sim
python main.py run-trading --strategy ma|meanrev|momentum
python main.py run-optimization --trials 100
python main.py run-economics           # Token economics design
```

## Use Cases

- **Designing novel mechanisms**: Staking APY curves, LP reward distribution, vesting schedules
- **Investment evaluation**: Monte Carlo price paths, portfolio risk metrics, VaR/CVaR
- **Trading system design**: Backtest strategies, tune parameters for production
- **Parameter optimization**: Bayesian optimization of strategy and mechanism params
- **Economics programs**: Token allocation, inflation schedules, protocol revenue models

## Dependencies

- Python 3.11
- NumPy, SciPy, Pandas
- Optuna (optimization)
- CCXT, Web3 (blockchain/crypto)
- Matplotlib, Seaborn (visualization)

## Academic Paper

An academic economic journal paper based on this project is available at:

- `paper/Crypto_Economics_Mechanism_Design_and_Trading_Optimization.md`

The paper covers mechanism design, incentive schemes, investment simulation, trading system parameterization, and optimization, with results from running the platform demo.

## License

MIT
