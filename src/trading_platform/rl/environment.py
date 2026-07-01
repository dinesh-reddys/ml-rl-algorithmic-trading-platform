from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class TradingStep:
    observation: np.ndarray
    reward: float
    done: bool
    info: dict[str, float]


class TradingEnvironment:
    """Small long/flat/short environment for policy experiments."""

    ACTIONS = {-1: "short", 0: "flat", 1: "long"}

    def __init__(
        self,
        features: pd.DataFrame,
        returns: pd.Series,
        transaction_cost_bps: float = 2.0,
    ) -> None:
        if len(features) != len(returns):
            raise ValueError("features and returns must have the same length")
        self.features = features.reset_index(drop=True)
        self.returns = returns.reset_index(drop=True).fillna(0.0)
        self.transaction_cost = transaction_cost_bps / 10_000
        self.index = 0
        self.position = 0

    def reset(self) -> np.ndarray:
        self.index = 0
        self.position = 0
        return self._observation()

    def step(self, action: int) -> TradingStep:
        if action not in self.ACTIONS:
            raise ValueError(f"Unsupported action {action}; expected one of {sorted(self.ACTIONS)}")
        previous_position = self.position
        self.position = action
        turnover = abs(self.position - previous_position)
        market_return = float(self.returns.iloc[self.index])
        reward = self.position * market_return - turnover * self.transaction_cost
        self.index += 1
        done = self.index >= len(self.features) - 1
        return TradingStep(
            observation=self._observation(),
            reward=reward,
            done=done,
            info={"position": float(self.position), "market_return": market_return, "turnover": float(turnover)},
        )

    def _observation(self) -> np.ndarray:
        row = self.features.iloc[min(self.index, len(self.features) - 1)]
        return row.to_numpy(dtype=np.float32)

