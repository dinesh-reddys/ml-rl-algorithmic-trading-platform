from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


@dataclass
class TorchMLPDirectionalModel:
    hidden_units: int = 64
    epochs: int = 12
    learning_rate: float = 1e-3
    batch_size: int = 128
    model_name: str = "torch-mlp-directional"

    def __post_init__(self) -> None:
        try:
            import torch
            from torch import nn
        except ImportError as exc:
            raise RuntimeError("Install the ml extra to train TorchMLPDirectionalModel") from exc

        self.torch = torch
        self.nn = nn
        self.scaler = StandardScaler()
        self.network = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> TorchMLPDirectionalModel:
        torch = self.torch
        nn = self.nn
        X_scaled = self.scaler.fit_transform(X).astype("float32")
        y_array = y.to_numpy(dtype="float32").reshape(-1, 1)

        self.network = nn.Sequential(
            nn.Linear(X_scaled.shape[1], self.hidden_units),
            nn.ReLU(),
            nn.Dropout(0.12),
            nn.Linear(self.hidden_units, self.hidden_units // 2),
            nn.ReLU(),
            nn.Linear(self.hidden_units // 2, 1),
        )
        optimizer = torch.optim.AdamW(self.network.parameters(), lr=self.learning_rate, weight_decay=1e-4)
        loss_fn = nn.BCEWithLogitsLoss()

        dataset = torch.utils.data.TensorDataset(torch.from_numpy(X_scaled), torch.from_numpy(y_array))
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        self.network.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = loss_fn(self.network(xb), yb)
                loss.backward()
                optimizer.step()
        return self

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if self.network is None:
            raise RuntimeError("Torch model has not been fitted")

        torch = self.torch
        X_scaled = self.scaler.transform(X).astype("float32")
        self.network.eval()
        with torch.no_grad():
            logits = self.network(torch.from_numpy(X_scaled)).numpy().ravel()
        up = 1 / (1 + np.exp(-logits))
        return np.column_stack([1 - up, up])

