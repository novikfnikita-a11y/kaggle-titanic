Kaggle Titanic. Python 3.12 и uv. sklearn Pipeline, группы конфигов Hydra, MLflow.

Установка: поставить зависимости, положить файлы соревнования в data/raw/train.csv и data/raw/test.csv (целевая колонка Survived, id колонка PassengerId), запустить MLflow UI, на который указывает conf/config.yaml (http://127.0.0.1:5000). Обучение пишет через него, поэтому UI должен работать заранее:

uv sync
uv run mlflow ui

обучение с дефолтными параметрами = logreg, feature_set baseline, импутация age_group_median, кодирование frequency, препроцессинг onehot, StratifiedKFold на 5 фолдов. сохраняется ансамбль из моделей фолдов



uv run main.py
uv run main.py model=rf feature_set=best
uv run main.py feature_set.use=[base,family,cabin]
uv run main.py imputation=none encoding=none

вариации:

uv run main.py mlflow.enabled=false
uv run main.py cv.ensemble=false
uv run main.py 'cv.splitter._target_=sklearn.model_selection.KFold'
uv run main.py model=catboost preprocessing=native

mlflow.enabled=false обучает без логирования в mlvlow 

cv.ensemble=false ---обучить 1 модель на всех фолдах . true - сохранить все модели и усреднять предсказания


через cv.splitter можно указать какой сплитер нужен как _target_. 
 
preprocessing=native передаёт категориальные колонки в CatBoost и LightGBM как category.

нейросеть активация, оптимизатор, лосс и планировщик задаются как _target_  в конфиге:

uv run main.py model=mlp feature_set=best
uv run main.py model=mlp model.estimator.hidden_sizes=[128,64,32] model.estimator.dropout=0.3 model.estimator.batchnorm=true
uv run main.py model=mlp 'model.estimator.activation={_target_:torch.nn.GELU}'
uv run main.py model=mlp 'model.estimator.optimizer={_target_:torch.optim.AdamW,lr:0.0003,weight_decay:0.0001}'
uv run main.py model=mlp 'model.estimator.scheduler={_target_:torch.optim.lr_scheduler.CosineAnnealingLR,T_max:100}'
uv run main.py model=mlp 'model.estimator.loss={_target_:torch.nn.CrossEntropyLoss}' model.estimator.epochs=200

estimator это kaggle_titanic.torch_models.TorchMLPClassifier, дефолты в conf/model/mlp.yaml. скалярные ручки: hidden_sizes (список размеров слоёв), dropout, batchnorm, epochs, batch_size, scheduler_interval (epoch|step), device. компоненты как _target_: activation (torch.nn.*), optimizer (torch.optim.*), loss (BCEWithLogitsLoss|CrossEntropyLoss), scheduler (любой torch lr_scheduler или null; шаг задаётся scheduler_interval). 

ран идентифицируется по run_id. (имя дефолтное у рана это {model}_{feature_set}_{config_hash})

тюнинг это отдельный ран через tune.py . метод подбора задаётся в конфиге (tuning=grid|random) сетка лежит в conf/model/<name>.yaml в ключе search:

примеры запуска тюнинга   : 

uv run tune.py model=rf
uv run tune.py model=rf tuning=random
uv run tune.py model=catboost preprocessing=native

Сабмит из рана или модели в mlflow:

uv run submit.py cli.run_id=<RUN_ID>
uv run submit.py cli.model_uri=models:/<name>/champion
uv run submit.py cli.run_id=<RUN_ID> cli.output_path=my_sub.csv

После загрузки на Kaggle записать Public LB скор в ран:

uv run record_lb.py cli.run_id=<RUN_ID> cli.score=0.78472 

record_lb.py привязывает скор с кагла к логам рана в млфлоу: cli.run_id указывает ран, cli.score это скор на лидерборде. Пишет метрику lb_public и тег lb_source, источник задаётся через cli.source . 
