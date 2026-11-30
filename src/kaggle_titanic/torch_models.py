from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from hydra.utils import instantiate
from scipy.sparse import issparse
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class TorchMLPClassifier(BaseEstimator, ClassifierMixin):
    """Бинарная классификация: один выход + BCEWithLogitsLoss, sigmoid на инференсе.
    scheduler_interval: "epoch" | "step".
    """

    def __init__(
        self,
        hidden_sizes: Sequence[int] = (64, 32),
        activation=None,
        batchnorm: bool = False,
        dropout: float = 0.0,
        optimizer=None,
        scheduler=None,
        scheduler_interval: str = "epoch",
        epochs: int = 50,
        batch_size: int = 64,
        random_state: int = 42,
        device: str = "cpu",
    ):
        self.hidden_sizes = hidden_sizes
        self.activation = activation
        self.batchnorm = batchnorm
        self.dropout = dropout
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.scheduler_interval = scheduler_interval
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state
        self.device = device

    def _build_network(self, n_features: int) -> nn.Module:
        """Вход -> скрытые слои -> 1 логит."""
        layers: list[nn.Module] = []
        prev = n_features
        for size in self.hidden_sizes:
            layers.append(nn.Linear(prev, size))
            if self.batchnorm:
                layers.append(nn.BatchNorm1d(size))
            layers.append(instantiate(self.activation))
            if self.dropout > 0:
                layers.append(nn.Dropout(self.dropout))
            prev = size
        layers.append(nn.Linear(prev, 1))
        return nn.Sequential(*layers)

    @staticmethod
    def _to_dense(X) -> np.ndarray:
        if issparse(X):
            X = X.toarray()
        return np.asarray(X, dtype=np.float32)

    def fit(self, X, y) -> "TorchMLPClassifier":
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        loss_fn = nn.BCEWithLogitsLoss()

        X = self._to_dense(X)
        y = np.asarray(y).astype(np.float32)

        self.classes_ = np.array([0, 1])
        self.n_features_in_ = X.shape[1]

        self.net_ = self._build_network(X.shape[1]).to(self.device)

        optimizer = instantiate(self.optimizer, params=self.net_.parameters())

        batch_size = min(self.batch_size, len(X))
        generator = torch.Generator().manual_seed(self.random_state)
        drop_last = self.batchnorm and len(X) % batch_size == 1
        loader = DataLoader(
            TensorDataset(
                torch.as_tensor(X, dtype=torch.float32),
                torch.as_tensor(y),
            ),
            batch_size=batch_size,
            shuffle=True,
            generator=generator,
            drop_last=drop_last,
        )

        scheduler = (
            instantiate(self.scheduler, optimizer=optimizer)
            if self.scheduler is not None
            else None
        )

        self.net_.train()
        for _ in range(self.epochs):
            for features, target in loader:
                features = features.to(self.device)
                target = target.to(self.device)

                optimizer.zero_grad()
                logits = self.net_(features).squeeze(1)
                batch_loss = loss_fn(logits, target)
                batch_loss.backward()
                optimizer.step()

                if scheduler is not None and self.scheduler_interval == "step":
                    scheduler.step()
            if scheduler is not None and self.scheduler_interval == "epoch":
                scheduler.step()

        return self

    def predict_proba(self, X) -> np.ndarray:
        check_is_fitted(self, "net_")
        X = self._to_dense(X)

        self.net_.eval()
        with torch.no_grad():
            logits = self.net_(
                torch.as_tensor(X, dtype=torch.float32, device=self.device)
            )
            positive = torch.sigmoid(logits.squeeze(1))
        positive = positive.cpu().numpy()
        return np.column_stack([1 - positive, positive])

    def predict(self, X) -> np.ndarray:
        """Порог вероятности 0.5."""
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]