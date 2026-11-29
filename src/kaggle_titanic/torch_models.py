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
    """Полносвязная сеть для бинарной/многоклассовой классификации в стиле sklearn.

    Бинарный режим (BCEWithLogitsLoss) даёт 1 логит, многоклассовый — по
    логиту на класс. Компоненты задаются через конфиг как _target_.

    Аргументы конструктора:
        hidden_sizes: размеры скрытых слоёв (число нейронов по слоям).
        activation: _target_ функции активации (torch.nn.*).
        batchnorm: добавить ли BatchNorm1d после каждого скрытого слоя.
        dropout: вероятность dropout (0 — выключен).
        optimizer: _target_ оптимизатора (torch.optim.*).
        loss: _target_ функции потерь (BCEWithLogitsLoss или CrossEntropyLoss).
        scheduler: _target_ lr-планировщика или None.
        scheduler_interval: шаг планировщика — "epoch" или "step".
        epochs: число эпох обучения.
        batch_size: размер батча.
        random_state: seed для torch/numpy и генератора DataLoader.
        device: устройство вычислений ("cpu" или "cuda").
    """

    def __init__(
        self,
        hidden_sizes: Sequence[int] = (64, 32),
        activation=None,
        batchnorm: bool = False,
        dropout: float = 0.0,
        optimizer=None,
        loss=None,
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
        self.loss = loss
        self.scheduler = scheduler
        self.scheduler_interval = scheduler_interval
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state
        self.device = device

    def _build_network(self, n_features: int, n_outputs: int) -> nn.Module:
        """Собирает Sequential: вход -> скрытые слои -> n_outputs логитов.

        Аргументы:
            n_features: число входных признаков.
            n_outputs: число выходных логитов (1 для бинарной, 2 для бинарной
                cross-entropy, K для многоклассовой).

        Возвращает:
            nn.Module, отображающий (n_features) -> (n_outputs,).
        """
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
        layers.append(nn.Linear(prev, n_outputs))
        return nn.Sequential(*layers)

    @staticmethod
    def _to_dense(X) -> np.ndarray:
        """Приводит вход к плотному float32 ndarray.

        Аргументы:
            X: разреженная матрица или array-подобное.

        Возвращает:
            Плотный np.ndarray[float32].
        """
        if issparse(X):
            X = X.toarray()
        return np.asarray(X, dtype=np.float32)

    def fit(self, X, y) -> "TorchMLPClassifier":
        """Обучает сеть на признаках X и метках y.

        Аргументы:
            X: признаки (разреженные или плотные), строк — объектов.
            y: метки классов (0/1 или 0..K-1), той же длины.

        Возвращает:
            self с обученными атрибутами net_, binary_ и n_features_in_.
        """
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        self.loss_fn_ = instantiate(self.loss)
        self.binary_ = isinstance(self.loss_fn_, nn.BCEWithLogitsLoss)

        X = self._to_dense(X)
        y = np.asarray(y).astype(np.float32 if self.binary_ else np.int64)

        self.classes_ = np.array([0, 1])
        self.n_features_in_ = X.shape[1]

        n_outputs = 1 if self.binary_ else 2
        self.net_ = self._build_network(X.shape[1], n_outputs).to(self.device)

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
                logits = self.net_(features)
                if self.binary_:
                    logits = logits.squeeze(1)
                batch_loss = self.loss_fn_(logits, target)
                batch_loss.backward()
                optimizer.step()

                if scheduler is not None and self.scheduler_interval == "step":
                    scheduler.step()
            if scheduler is not None and self.scheduler_interval == "epoch":
                scheduler.step()

        return self

    def predict_proba(self, X) -> np.ndarray:
        """Считает вероятности классов в режиме eval.

        Аргументы:
            X: признаки (разреженные или плотные), строк — объектов.

        Возвращает:
            ndarray формы (n_samples, 2): [P(class 0), P(class 1)].
        """
        check_is_fitted(self, "net_")
        X = self._to_dense(X)

        self.net_.eval()
        with torch.no_grad():
            logits = self.net_(
                torch.as_tensor(X, dtype=torch.float32, device=self.device)
            )
            if self.binary_:
                positive = torch.sigmoid(logits.squeeze(1))
            else:
                positive = torch.softmax(logits, dim=1)[:, 1]
        positive = positive.cpu().numpy()
        return np.column_stack([1 - positive, positive])

    def predict(self, X) -> np.ndarray:
        """Возвращает метки классов при пороге вероятности 0.5.

        Аргументы:
            X: признаки (разреженные или плотные), строк — объектов.

        Возвращает:
            ndarray целочисленных меток (0/1).
        """
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]
