import warnings
from pathlib import Path

import hydra
import mlflow
from omegaconf import DictConfig, OmegaConf

from kaggle_titanic.data import load_data
from kaggle_titanic.pipeline import build_from_config
from kaggle_titanic.tracking import (
    config_fingerprint,
    connect,
    cv_label,
    log_config,
    log_fold_metrics,
    log_metrics,
    log_model,
    log_params,
    log_selected_features,
    log_submission,
    log_tags,
    model_label,
    register_model,
)
from kaggle_titanic.training import train_model

warnings.filterwarnings("ignore", message=".*register_new_resolver.*")
warnings.filterwarnings("ignore", message=".*Implicit conversion from Version to str.*")


@hydra.main(
    config_path="conf",
    config_name="config",
    version_base="1.3",
)
def main(cfg: DictConfig) -> None:
    project_root = Path(__file__).resolve().parent

    dataset = load_data(config=cfg, project_root=project_root)

    estimator_cfg = cfg.ensemble.get("estimator") or cfg.model.estimator
    print(f"\nmodel: {model_label(cfg)}")
    print(f"estimator config:\n{OmegaConf.to_yaml(estimator_cfg)}")
    print(f"feature set:\n{OmegaConf.to_yaml(cfg.feature_set)}")
    print(f"X_train shape: {dataset.x_train.shape}")
    print(f"y_train shape: {dataset.y_train.shape}")

    pipeline, selected_features = build_from_config(cfg)

    print(f"\nselected features ({len(selected_features)}):")
    for feature in selected_features:
        print(f"   {feature}")

    print("\npipeline steps:")
    for step_name, step in pipeline.steps:
        print(f"  {step_name}: {step.__class__.__name__}")

    result = train_model(
        pipeline=pipeline,
        dataset=dataset,
        cv_config=cfg.cv,
        id_column=cfg.data.id_column,
    )

    label = model_label(cfg)
    fingerprint = config_fingerprint(cfg)

    if cfg.get("save_submission"):
        submission_path = Path(
            cfg.cli.get("output_path")
            or project_root
            / "data"
            / "submissions"
            / f"{label}_{cfg.feature_set.name}_{fingerprint}.csv"
        )
        submission_path.parent.mkdir(parents=True, exist_ok=True)
        result.test_predictions.to_csv(submission_path, index=False)
        print(f"\nsubmission saved to {submission_path}")

    if not cfg.mlflow.enabled:
        print("\nlogging disabled (mlflow.enabled=false)")
        return

    connect(cfg)
    mlflow.set_experiment(cfg.mlflow.experiment_name)

    run_name = (
        cfg.mlflow.get("run_name")
        or f"{label}_{cfg.feature_set.name}_{fingerprint}"
    )

    with mlflow.start_run(run_name=run_name):

        log_config(cfg)
        log_params(cfg)
        log_tags(cfg, fingerprint)
        log_selected_features(selected_features)

        log_metrics(result.metrics)
        log_fold_metrics(result.fold_metrics)
        log_submission(result.test_predictions)

        model_uri = log_model(
            result.model,
            X_train_sample=dataset.x_train.head(5),
        )

        if cfg.mlflow.register_model:
            register_model(
                model_uri=model_uri,
                name=f"titanic-{label.lower()}",
                tags={"cv_accuracy_mean": str(result.metrics["cv_accuracy_mean"])},
                description=(
                    f"model={label} | feature_set={cfg.feature_set.name} | "
                    f"seed={cfg.seed} | cv={cv_label(cfg)}"
                ),
                min_accuracy=cfg.mlflow.register_if_better_than,
            )


if __name__ == "__main__":
    main()
