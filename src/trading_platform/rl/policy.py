from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ThresholdPolicy:
    """RL-style policy baseline that maps directional probability to position."""

    long_threshold: float = 0.6
    short_threshold: float = 0.4

    def act(self, probability_up: float | np.ndarray) -> int:
        probability = float(np.asarray(probability_up).ravel()[0])
        if probability >= self.long_threshold:
            return 1
        if probability <= self.short_threshold:
            return -1
        return 0

