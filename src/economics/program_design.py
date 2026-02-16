"""
Contributing to the design of Economics programs and applications.

Token economics, protocol revenue models, and economic parameter design.
"""

from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np


@dataclass
class TokenAllocation:
    """Token allocation for a program."""
    category: str
    percentage: float
    vesting_months: int
    cliff_months: int = 0


@dataclass
class EconomicsProgram:
    """
    Design framework for crypto economics programs.
    Combines tokenomics, incentives, and revenue streams.
    """

    def __init__(
        self,
        total_supply: float,
        allocations: Optional[List[TokenAllocation]] = None,
    ):
        self.total_supply = total_supply
        self.allocations = allocations or []

    def add_allocation(
        self,
        category: str,
        percentage: float,
        vesting_months: int,
        cliff_months: int = 0,
    ):
        """Add token allocation category."""
        self.allocations.append(
            TokenAllocation(
                category=category,
                percentage=percentage,
                vesting_months=vesting_months,
                cliff_months=cliff_months,
            )
        )

    def circulating_supply_at_month(self, month: int) -> float:
        """Calculate circulating supply at given month."""
        circulating = 0.0
        for alloc in self.allocations:
            tokens = self.total_supply * (alloc.percentage / 100)
            if month < alloc.cliff_months:
                continue
            elapsed = month - alloc.cliff_months
            vest_period = alloc.vesting_months - alloc.cliff_months
            if elapsed >= vest_period:
                circulating += tokens
            else:
                circulating += tokens * (elapsed / vest_period)
        return circulating

    def inflation_schedule(self, months: int) -> np.ndarray:
        """Generate inflation rate schedule."""
        supply = np.array([self.circulating_supply_at_month(m) for m in range(months + 1)])
        inflation = np.diff(supply) / (supply[:-1] + 1e-10)
        return np.concatenate([[0], inflation])


@dataclass
class TokenEconomics:
    """
    Token economics model: supply, demand, and valuation.
    """

    def __init__(
        self,
        max_supply: float,
        initial_supply: float,
        burn_rate: float = 0.0,
    ):
        self.max_supply = max_supply
        self.initial_supply = initial_supply
        self.burn_rate = burn_rate

    def supply_at_time(self, t: float, emission_rate: float = 0.0) -> float:
        """Supply at time t with emission and burn."""
        emitted = self.initial_supply * (1 + emission_rate) ** t
        burned = emitted * self.burn_rate * t
        return min(emitted - burned, self.max_supply)

    def implied_fdv(
        self,
        price: float,
        circulating: float,
    ) -> float:
        """Fully diluted valuation."""
        return self.max_supply * price

    def implied_circ_mcap(self, price: float, circulating: float) -> float:
        """Circulating market cap."""
        return circulating * price


@dataclass
class ProtocolRevenueModel:
    """
    Protocol revenue and fee structure design.
    """

    def __init__(
        self,
        base_fee_bps: int = 30,
        volume_sensitivity: float = 0.0,
        tier_breaks: Optional[List[tuple]] = None,
    ):
        self.base_fee_bps = base_fee_bps
        self.volume_sensitivity = volume_sensitivity
        self.tier_breaks = tier_breaks or [(0, 30), (1e6, 25), (1e7, 20)]

    def fee_for_volume(self, volume_usd: float) -> float:
        """Calculate fee in bps for given volume."""
        fee_bps = self.base_fee_bps
        for break_volume, break_fee in sorted(self.tier_breaks):
            if volume_usd >= break_volume:
                fee_bps = break_fee
        return fee_bps / 10000

    def revenue_from_volume(self, volume_usd: float) -> float:
        """Protocol revenue from trading volume."""
        return volume_usd * self.fee_for_volume(volume_usd)
