from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class GroupMedianImputer(BaseEstimator, TransformerMixin):
    """Заполняет пропуски в колонке медианой по группам, выученной на train.

    Медианы считаются на обучающей выборке (fit); значения из незнакомых
    групп заполняются глобальной медианой train. Пропуски в целевой колонке
    заполняются на transform.
    """

    def __init__(
        self,
        column: str = "Age",
        group_by: tuple[str, ...] = ("Title", "Pclass"),
    ):
        self.column = column
        self.group_by = group_by

    def fit(self, X: pd.DataFrame, y=None) -> "GroupMedianImputer":
        """Запоминает глобальную и групповые медианы колонки column.

        Аргументы:
            X: DataFrame с колонкой column и колонками group_by.
            y: не используется (совместимость с интерфейсом sklearn).

        Возвращает:
            self с атрибутами global_median_ и group_medians_ (dict по
            кортежам значений группирующих колонок).
        """
        self.global_median_ = X[self.column].median()

        medians = X.groupby(list(self.group_by))[self.column].median()
        self.group_medians_ = {
            key if isinstance(key, tuple) else (key,): value
            for key, value in medians.items()
        }
        return self

    def transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        """Заполняет пропуски в column по выученным медианам.

        Аргументы:
            X: DataFrame с колонкой column и колонками group_by.
            y: не используется (совместимость с интерфейсом sklearn).

        Возвращает:
            Копию X без пропусков в колонке column.
        """
        X = X.copy()

        keys = zip(*(X[column] for column in self.group_by))
        fill = pd.Series(
            [self.group_medians_.get(key, self.global_median_) for key in keys],
            index=X.index,
        ).fillna(self.global_median_)

        X[self.column] = X[self.column].fillna(fill)
        return X


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Добавляет частоту значений колонки, посчитанную на train (fit).

    Аргументы конструктора:
        column: колонка, по которой считается частота.
        output_column: имя новой колонки; по умолчанию f"{column}_freq".
    """

    def __init__(
        self,
        column: str,
        output_column: str | None = None,
    ):
        self.column = column
        self.output_column = output_column

    def fit(self, X: pd.DataFrame, y=None) -> "FrequencyEncoder":
        """Считает частоты значений колонки column на обучающей выборке.

        Аргументы:
            X: DataFrame с колонкой column.
            y: не используется (совместимость с интерфейсом sklearn).

        Возвращает:
            self с атрибутом frequencies_ (dict значение -> частота).
        """
        self.frequencies_ = X[self.column].value_counts(dropna=False).to_dict()
        return self

    def transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        """Добавляет колонку с частотой (0 для не встреченных значений).

        Аргументы:
            X: DataFrame с колонкой column.
            y: не используется (совместимость с интерфейсом sklearn).

        Возвращает:
            Копию X с добавленной числовой колонкой частот.
        """
        X = X.copy()

        name = self.output_column or f"{self.column}_freq"
        X[name] = X[self.column].map(self.frequencies_).fillna(0).astype(float)
        return X


class SelectColumns(BaseEstimator, TransformerMixin):
    """Оставляет только выбранные колонки для нативного режима (CatBoost/LGBM).

    Числовые колонки отдаются как есть, категориальные помечаются dtype
    "category" (пропуски -> "Missing"), чтобы бустинги работали с ними
    нативно.

    Аргументы конструктора:
        numeric: список числовых колонок.
        categorical: список категориальных колонок.
    """

    def __init__(self, numeric=(), categorical=()):
        self.numeric = numeric
        self.categorical = categorical

    def fit(self, X: pd.DataFrame, y=None) -> "SelectColumns":
        """Ничего не выучивает; нужен для интерфейса sklearn.

        Аргументы:
            X: DataFrame с колонками numeric и categorical.
            y: не используется.

        Возвращает:
            self.
        """
        return self

    def transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        """Приводит категориальные колонки к dtype "category" и отбирает нужные.

        Аргументы:
            X: DataFrame с колонками numeric и categorical.
            y: не используется.

        Возвращает:
            DataFrame из колонок numeric + categorical, где категориальные
            имеют dtype "category".
        """
        X = X.copy()
        for column in self.categorical:
            values = X[column].where(X[column].notna(), "Missing")
            X[column] = values.astype(str).astype("category")
        return X[list(self.numeric) + list(self.categorical)]
