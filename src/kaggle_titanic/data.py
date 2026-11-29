from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from omegaconf import DictConfig


@dataclass(frozen=True)
class DatasetBundle:
    """Данные, которые pipeline получает на вход обучения и предсказания.

    x_train: признаки train (все колонки train.csv кроме target и id).
    y_train: целевой класс Survived (0/1) обучающей выборки.
    x_test: признаки test.csv в том же порядке колонок, что и x_train.
    test_ids: колонка PassengerId теста для формирования сабмита.
    """

    x_train: pd.DataFrame
    y_train: pd.Series
    x_test: pd.DataFrame
    test_ids: pd.Series


def load_data(config: DictConfig, project_root: str | Path) -> DatasetBundle:
    """Читает train/test и разделяет их на признаки, target и id.

    Аргументы:
        config: конфиг Hydra с секцией data (train_path, test_path, target,
            id_column).
        project_root: корень проекта, относительно которого лежат пути к файлам.

    Возвращает:
        DatasetBundle с признаками train/test, целевым классом и id теста.
    """
    root = Path(project_root).expanduser().resolve()
    data_config = config.data
    target_column = str(data_config.target)
    id_column = str(data_config.id_column)

    train_df = pd.read_csv(root / str(data_config.train_path))
    test_df = pd.read_csv(root / str(data_config.test_path))

    feature_columns = [
        column
        for column in train_df.columns
        if column not in {target_column, id_column}
    ]

    return DatasetBundle(
        x_train=train_df[feature_columns].copy(),
        y_train=train_df[target_column].copy(),
        x_test=test_df[feature_columns].copy(),
        test_ids=test_df[id_column].copy(),
    )
