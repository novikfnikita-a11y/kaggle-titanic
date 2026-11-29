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
) -> tuple[list[str], list[str], dict[str, list]]:
    """Разворачивает группы признаков в плоские списки колонок.

    Аргументы:
        groups: конфиг groups (имя группы -> ключи numeric/categorical/
            ordinal), единый источник описания признаков.
        feature_set: конфиг набора (use — список имён групп, exclude —
            колонки-исключения).

    Возвращает:
        (numeric, categorical, ordinal): два списка имён колонок и словарь
        ordinal колонка -> упорядоченный список уровней.
    """
    exclude = set(feature_set.get("exclude", []) or [])

    numeric: list[str] = []
    categorical: list[str] = []
    ordinal: dict[str, list] = {}

    for name in feature_set.use:
        group = groups[name]

        numeric += [c for c in group.get("numeric", []) or [] if c not in exclude]
        categorical += [
            c for c in group.get("categorical", []) or [] if c not in exclude
        ]
        for column, categories in (group.get("ordinal", {}) or {}).items():
            if column not in exclude:
                ordinal[column] = list(categories)

    return numeric, categorical, ordinal


def categorical_columns(
    categorical: list[str],
    ordinal: dict[str, list],
) -> list[str]:
    """Объединяет категориальные и ordinal-колонки в один список имён.

    Аргументы:
        categorical: список номинальных категориальных колонок.
        ordinal: словарь ordinal колонка -> уровни.

    Возвращает:
        Список имён: сначала categorical, затем ключи ordinal.
    """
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
    """Собирает sklearn Pipeline: features -> encode -> impute -> prep -> clf.

    Все выучиваемые преобразования (импутация, кодирование, масштаб, one-hot)
    стоят внутри Pipeline, поэтому на CV фитятся только на train-фолде.

    Аргументы:
        numeric: имена числовых колонок.
        categorical: имена номинальных категориальных колонок.
        ordinal: ordinal колонки -> уровни (для OrdinalEncoder).
        estimator: финальный классификатор или None (тогда pipeline без clf).
        imputer: пользовательский импутер (например GroupMedianImputer) или None.
        encoders: список трансформеров, добавляющих колонки (частоты).
        scale: масштабировать ли числовые и ordinal-колонки.
        native_categorical: если True, категориальные передаются бустингу
            как dtype "category" без one-hot (см. SelectColumns).

    Возвращает:
        sklearn Pipeline, принимающий raw-DataFrame и выдающий предсказания
        (при заданном estimator).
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
    """Собирает полный pipeline одной базовой модели ансамбля.

    У каждой базовой модели свои признаки и препроцессинг: spec задаёт
    estimator, feature_set (use/exclude/scale), imputer, encoders,
    native_categorical и, опционально, cat_feature_arg.

    Аргументы:
        spec: конфиг базовой модели (estimator, feature_set, imputer,
            encoders, native_categorical, cat_feature_arg).
        groups: общий конфиг groups (источник описания признаков).

    Возвращает:
        (pipeline, columns): pipeline от raw-строк до предсказания и список
        колонок на входе estimator'а.
    """
    numeric, categorical, ordinal = resolve_feature_columns(
        groups, spec.feature_set
    )
    cat_columns = categorical_columns(categorical, ordinal)

    estimator = instantiate(spec.estimator)
    native_categorical = spec.get("native_categorical", False)
    cat_arg = spec.get("cat_feature_arg")
    if cat_arg:
        estimator.set_params(**{cat_arg: tuple(cat_columns)})
        native_categorical = True

    imputer_cfg = spec.get("imputer")
    imputer = instantiate(imputer_cfg) if imputer_cfg else None
    encoders = [instantiate(encoder) for encoder in spec.get("encoders", [])]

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
    """Собирает Voting/Stacking ансамбль из базовых моделей.

    Каждая базовая модель — полный pipeline (features -> ... -> prep -> clf)
    со своими признаками и препроцессингом. Контейнер задаётся через
    ensemble_cfg._target_ (sklearn.ensemble.*), базовые модели — в
    ensemble_cfg.estimators как словарь name -> spec.

    Аргументы:
        ensemble_cfg: конфиг контейнера (_target_, estimators) и его параметры
            (voting, weights, final_estimator, cv, passthrough, n_jobs).
        groups: общий конфиг groups.

    Возвращает:
        (estimator, columns): инстанцированный ансамбль и объединённый список
        колонок базовых моделей.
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
    """Инстанцирует pipeline и финальный estimator из конфига Hydra.

    Если задан cfg.ensemble.estimator (Voting/Stacking) — собирается ансамбль,
    где каждая базовая модель имеет свои признаки и препроцессинг. Иначе
    собирается одиночная модель из cfg.model.estimator на общем препроцессинге.

    Аргументы:
        cfg: полный конфиг (ensemble.estimator либо model.estimator,
            imputation.imputer, encoding.encoders, groups, feature_set,
            preprocessing).

    Возвращает:
        (pipeline, columns): собранный Pipeline и список имён колонок,
        скормленных финальному estimator'у (для логирования).
    """
    ensemble_cfg = cfg.ensemble.get("estimator")
    if ensemble_cfg is not None:
        estimator, columns = build_ensemble(ensemble_cfg, cfg.groups)
        return Pipeline(steps=[("clf", estimator)]), columns

    imputer_cfg = cfg.imputation.get("imputer")
    imputer = instantiate(imputer_cfg) if imputer_cfg else None
    encoders = [instantiate(encoder) for encoder in cfg.encoding.encoders]

    numeric, categorical, ordinal = resolve_feature_columns(
        cfg.groups, cfg.feature_set
    )
    cat_columns = categorical_columns(categorical, ordinal)

    native_categorical = cfg.preprocessing.get("native_categorical", False)
    estimator = instantiate(cfg.model.estimator)
    cat_arg = cfg.model.get("cat_feature_arg")
    if cat_arg:
        estimator.set_params(**{cat_arg: tuple(cat_columns)})
        native_categorical = True

    pipeline = build_pipeline(
        numeric=numeric,
        categorical=categorical,
        ordinal=ordinal,
        estimator=estimator,
        imputer=imputer,
        encoders=encoders,
        scale=cfg.feature_set.scale,
        native_categorical=native_categorical,
    )

    return pipeline, numeric + cat_columns
