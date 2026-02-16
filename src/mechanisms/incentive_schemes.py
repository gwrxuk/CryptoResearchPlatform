"""
Designing novel mechanisms and incentive schemes for blockchain/cryptocurrency.

Implements token-based incentive models: staking, liquidity provision, and vesting.
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class IncentiveParams:
    """Parameters for incentive mechanism design."""
    base_apr: float
    max_apr: float
    decay_rate: float
    min_stake: float
    max_stake: float


class StakingIncentiveModel:
    """
    Staking incentive mechanism with diminishing returns.
    Models APY based on total stake and individual staking amount.
    """

    def __init__(self, params: IncentiveParams):
        self.params = params

    def calculate_apr(self, total_staked: float, individual_stake: float) -> float:
        """
        APR with diminishing returns as total stake increases.
        Encourages early participation while maintaining sustainability.
        """
        if total_staked <= 0:
            return self.params.max_apr

        utilization = total_staked / (self.params.max_stake + 1e-10)
        decay_factor = np.exp(-self.params.decay_rate * utilization)
        apr = self.params.base_apr + (self.params.max_apr - self.params.base_apr) * decay_factor
        return float(np.clip(apr, self.params.base_apr, self.params.max_apr))

    def expected_rewards(
        self,
        total_staked: float,
        individual_stake: float,
        duration_days: float
    ) -> float:
        """Calculate expected rewards for a staking duration."""
        apr = self.calculate_apr(total_staked, individual_stake)
        return individual_stake * (apr / 100) * (duration_days / 365)


class LiquidityIncentiveModel:
    """
    Liquidity provision incentive model (e.g., AMM LP rewards).
    Implements volume-based and TVL-based reward distribution.
    """

    def __init__(
        self,
        total_reward_pool: float,
        volume_weight: float = 0.8,
        tvl_weight: float = 0.2,
    ):
        self.total_reward_pool = total_reward_pool
        self.volume_weight = volume_weight
        self.tvl_weight = tvl_weight

    def distribute_rewards(
        self,
        lp_volumes: np.ndarray,
        lp_tvls: np.ndarray,
    ) -> np.ndarray:
        """
        Distribute rewards across LPs based on volume and TVL contribution.
        """
        if len(lp_volumes) != len(lp_tvls):
            raise ValueError("LP volumes and TVLs must have same length")

        total_volume = np.sum(lp_volumes) + 1e-10
        total_tvl = np.sum(lp_tvls) + 1e-10

        volume_share = lp_volumes / total_volume
        tvl_share = lp_tvls / total_tvl

        combined_score = (
            self.volume_weight * volume_share +
            self.tvl_weight * tvl_share
        )
        total_score = np.sum(combined_score) + 1e-10
        reward_share = combined_score / total_score

        return self.total_reward_pool * reward_share


class TokenVestingModel:
    """
    Token vesting schedule with cliff and linear unlock.
    """

    def __init__(
        self,
        total_tokens: float,
        cliff_months: int = 12,
        vesting_months: int = 48,
    ):
        self.total_tokens = total_tokens
        self.cliff_months = cliff_months
        self.vesting_months = vesting_months

    def unlocked_at_month(self, month: int) -> float:
        """Calculate tokens unlocked at a given month."""
        if month < self.cliff_months:
            return 0.0

        elapsed = month - self.cliff_months
        vesting_period = self.vesting_months - self.cliff_months
        if elapsed >= vesting_period:
            return self.total_tokens

        return self.total_tokens * (elapsed / vesting_period)

    def schedule(self, months: int) -> np.ndarray:
        """Generate full vesting schedule."""
        return np.array([self.unlocked_at_month(m) for m in range(months + 1)])
