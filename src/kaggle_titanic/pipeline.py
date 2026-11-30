from __future__ import annotations

from typing import Any, Iterable

from hydra.utils import get_class, instantiate
from omegaconf import DictConfig, OmegaConf
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

from .features import add_features
from .transformers import SelectColumns


def resolve_feature_columns(
    groups: DictConfig,
    feature_set: DictConfig,
) -> tuple[list[str], list[str], dict[str, list], list]:
    """Возвращает (numeric, categorical, ordinal, encoders); exclude выбрасывает
    колонки, ordinal — dict колонка -> упорядоченные уровни, encoders — энкодеры
    выбранных групп, чьи выходные колонки реально вошли в numeric."""
    exclude = set(feature_set.get("exclude", []) or [])

    numeric: list[str] = []
    categorical: list[str] = []
    ordinal: dict[str, list] = {}
    encoders: list = []

    for name in feature_set.use:
        group = groups[name]

        numeric += [c for c in group.get("numeric", []) or [] if c not in exclude]
        categorical += [
            c for c in group.get("categorical", []) or [] if c not in exclude
        ]
        for column, categories in (group.get("ordinal", {}) or {}).items():
            if column not in exclude:
                ordinal[column] = list(categories)
        encoders += list(group.get("encoders", []) or [])

    selected = set(numeric)
    encoders = [
        encoder
        for encoder in encoders
        if (encoder.get("output_column") or f"{encoder.get('column')}_freq")
        in selected
    ]

    return numeric, categorical, ordinal, encoders


def categorical_columns(
    categorical: list[str],
    ordinal: dict[str, list],
) -> list[str]:
    return list(categorical) + list(ordinal)


def build_pipeline(
    numeric: list[str],
    categorical: list[str],
    ordinal: dict[str, list] | None = None,
    estimator: Any | None = None,
    imputer: Any | None = None,
    encoders: Iterable[Any] = (),
    scale: bool = True,
    native_categorical: bool = False,
) -> Pipeline:
    """Порядок шагов: features -> encode -> impute -> prep -> clf.

    Выучиваемые шаги стоят внутри Pipeline, поэтому на CV фитятся только на
    train-фолде. native_categorical=True отдаёт категориальные как dtype
    "category" без one-hot.
    """
    ordinal = ordinal or {}

    steps: list[tuple[str, Any]] = [("features", FunctionTransformer(add_features))]

    encoders = list(encoders)
    if encoders:
        steps.append(
            ("encode", Pipeline([(f"enc{i}", e) for i, e in enumerate(encoders)]))
        )

    if imputer is not None:
        steps.append(("impute", imputer))

    if native_categorical:
        cat_columns = categorical_columns(categorical, ordinal)
        steps.append(("select", SelectColumns(numeric, cat_columns)))
        if estimator is not None:
            steps.append(("clf", estimator))
        return Pipeline(steps=steps)

    transformers = []
    if numeric:
        num_steps = [("imp", SimpleImputer(strategy="median"))]
        if scale:
            num_steps.append(("sc", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), numeric))

    if categorical:
        cat_steps = [
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("enc", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
        transformers.append(("cat", Pipeline(cat_steps), categorical))

    if ordinal:
        ord_columns = list(ordinal)
        ord_categories = [list(ordinal[column]) for column in ord_columns]
        ord_steps = [
            ("imp", SimpleImputer(strategy="most_frequent")),
            (
                "enc",
                OrdinalEncoder(
                    categories=ord_categories,
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
        if scale:
            ord_steps.append(("sc", StandardScaler()))
        transformers.append(("ord", Pipeline(ord_steps), ord_columns))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.3,
        verbose_feature_names_out=True,
    )
    steps.append(("prep", preprocessor))

    if estimator is not None:
        steps.append(("clf", estimator))

    return Pipeline(steps=steps)


def build_base_pipeline(
    spec: DictConfig,
    groups: DictConfig,
) -> tuple[Pipeline, list[str]]:
    """Полный pipeline одной базовой модели (свои признаки/препроцессинг).
    spec.cat_feature_arg включает native-режим. Возвращает (pipeline, columns).
    """
    numeric, categorical, ordinal, group_encoders = resolve_feature_columns(
        groups, spec.feature_set
    )
    cat_columns = categorical_columns(categorical, ordinal)

    estimator = instantiate(spec.estimator)
    native_categorical = spec.get("native_categorical", False)
    cat_arg = spec.get("cat_feature_arg")
    if cat_arg:
        estimator.set_params(**{cat_arg: tuple(cat_columns)})

    supports_native = bool(cat_arg) or bool(
        spec.get("supports_native_categorical", False)
    )
    if native_categorical and not supports_native:
        raise ValueError(
            f"preprocessing=native требует эстиматор, принимающий dtype "
            f"'category' (получен {type(estimator).__name__}); "
            f"используй preprocessing=onehot"
        )
    native_categorical = native_categorical or bool(cat_arg)

    imputer_cfg = spec.get("imputer")
    imputer = instantiate(imputer_cfg) if imputer_cfg else None
    encoders = [instantiate(encoder) for encoder in group_encoders]

    pipeline = build_pipeline(
        numeric=numeric,
        categorical=categorical,
        ordinal=ordinal,
        estimator=estimator,
        imputer=imputer,
        encoders=encoders,
        scale=spec.feature_set.get("scale", True),
        native_categorical=native_categorical,
    )
    return pipeline, numeric + cat_columns


def build_ensemble(
    ensemble_cfg: DictConfig,
    groups: DictConfig,
) -> tuple[Any, list[str]]:
    """Контейнер задаётся ensemble_cfg._target_, базовые модели — словарь
    estimators (name -> spec). Возвращает (estimator, columns).
    """
    base: list[tuple[str, Pipeline]] = []
    columns: list[str] = []
    for name, spec in ensemble_cfg.estimators.items():
        pipeline, model_columns = build_base_pipeline(spec, groups)
        base.append((name, pipeline))
        columns += model_columns

    container = get_class(str(ensemble_cfg["_target_"]))
    kwargs: dict[str, Any] = {}
    for key, value in ensemble_cfg.items():
        if key in ("_target_", "estimators"):
            continue
        kwargs[key] = instantiate(value) if OmegaConf.is_config(value) else value

    return container(base, **kwargs), list(dict.fromkeys(columns))


def build_from_config(cfg: DictConfig) -> tuple[Pipeline, list[str]]:
    """cfg.ensemble.estimator задан -> ансамбль, иначе одиночная модель.
    Возвращает (pipeline, columns).
    """
    ensemble_cfg = cfg.ensemble.get("estimator")
    if ensemble_cfg is not None:
        estimator, columns = build_ensemble(ensemble_cfg, cfg.groups)
        return Pipeline(steps=[("clf", estimator)]), columns

    spec = OmegaConf.create({
        "seed": cfg.seed,
        "estimator": cfg.model.estimator,
        "cat_feature_arg": cfg.model.get("cat_feature_arg"),
        "supports_native_categorical": cfg.model.get(
            "supports_native_categorical", False
        ),
        "feature_set": cfg.feature_set,
        "imputer": cfg.imputation.get("imputer"),
        "native_categorical": cfg.preprocessing.get("native_categorical", False),
    })
    return build_base_pipeline(spec, cfg.groups)
