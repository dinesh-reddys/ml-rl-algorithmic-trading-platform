from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WalkForwardSplit:
    train_index: np.ndarray
    validation_index: np.ndarray
    fold: int


@dataclass(frozen=True)
class WalkForwardSplitter:
    """Expanding-window validation for time-ordered market observations."""

    n_splits: int = 5
    min_train_size: int = 252
    validation_size: int = 63
    step_size: int = 63

    def split(self, n_samples: int) -> Iterator[WalkForwardSplit]:
        if n_samples <= self.min_train_size + self.validation_size:
            raise ValueError("Not enough samples for the configured walk-forward split")

        start = self.min_train_size
        fold = 0
        while fold < self.n_splits and start + self.validation_size <= n_samples:
            train_index = np.arange(0, start)
            validation_index = np.arange(start, start + self.validation_size)
            yield WalkForwardSplit(train_index=train_index, validation_index=validation_index, fold=fold)
            start += self.step_size
            fold += 1

