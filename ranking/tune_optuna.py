import argparse
import fcntl
import json
import shutil
from pathlib import Path

import mlflow
import optuna
import pandas as pd
from catboost import CatBoostRanker, Pool
from optuna.trial import TrialState

from ranking.experiment_cross_encoder import save_metrics
from ranking.experiment_search_features import DATASET
from ranking.metrics import ndcg_at_10
from ranking.train import CATEGORICAL, ROOT


GRID = [
    {"depth": depth, "learning_rate": rate}
    for depth in (6, 8)
    for rate in (0.1, 0.03)
]
ITERATIONS = 600
EVAL_PERIOD = 100


def queue_trials(study):
    for trial in study.get_trials(states=(TrialState.RUNNING,)):
        study.tell(trial.number, state=TrialState.FAIL)
    completed = study.get_trials(states=(TrialState.COMPLETE, TrialState.WAITING))
    for params in GRID:
        if not any(trial.user_attrs.get("grid_params") == params for trial in completed):
            study.enqueue_trial(params, user_attrs={"grid_params": params})
    return len(study.get_trials(states=(TrialState.WAITING,)))


def tune(study, count, source, output, datasets, features, baseline):
    train_columns = [*features, "search_id", "target"]
    train = pd.read_parquet(source / "train.parquet", columns=train_columns)
    train = train.sort_values("search_id", kind="stable")
    pool = Pool(train[features], label=train["target"],
                group_id=train["search_id"], cat_features=CATEGORICAL)
    del train
    valid = pd.read_parquet(source / "validation.parquet")
    valid_pool = Pool(valid[features], cat_features=CATEGORICAL)

    def objective(trial):
        depth = trial.suggest_categorical("depth", [6, 8])
        rate = trial.suggest_categorical("learning_rate", [0.1, 0.03])
        trial_dir = output / f"depth-{depth}-lr-{rate}"
        trial_dir.mkdir(exist_ok=True)
        params = dict(depth=depth, learning_rate=rate, iterations=ITERATIONS)
        print(f"Trial {trial.number}: depth={depth}, learning_rate={rate}", flush=True)

        with mlflow.start_run(run_name=f"optuna-d{depth}-lr{rate}") as run:
            trial.set_user_attr("mlflow_run", run.info.run_id)
            mlflow.log_params({
                **params,
                "dataset_version": datasets["dataset_version"],
                "train_sha256": datasets["train_sha256"],
                "cross_encoder_revision": datasets["cross_encoder_revision"],
                "validation_day": 4,
                "features": ", ".join(features),
                "eval_period": EVAL_PERIOD,
            })
            model = CatBoostRanker(**params, train_dir=str(trial_dir))
            model.fit(pool, verbose=EVAL_PERIOD, save_snapshot=True,
                      snapshot_file=str(trial_dir / "training.cbsnapshot"))

            best_score, best_trees = -1.0, 0
            predictions = model.staged_predict(valid_pool, eval_period=EVAL_PERIOD)
            for trees, scores in zip(range(EVAL_PERIOD, ITERATIONS + 1, EVAL_PERIOD), predictions, strict=True):
                ndcg = ndcg_at_10(valid, scores)
                mlflow.log_metric("ndcg_at_10_by_tree_count", ndcg, step=trees)
                if ndcg > best_score:
                    best_score, best_trees = ndcg, trees
            model.shrink(best_trees)
            path = trial_dir / "ranker.cbm"
            temporary = path.with_suffix(".tmp")
            model.save_model(str(temporary))
            temporary.replace(path)
            trial.set_user_attr("model", str(path))
            trial.set_user_attr("best_trees", best_trees)
            mlflow.log_metrics({
                "ndcg_at_10": best_score, "best_trees": best_trees,
                "baseline_ndcg_at_10": baseline, "delta_vs_baseline": best_score - baseline,
            })
            mlflow.log_artifact(str(path), artifact_path="model")
            mlflow.log_artifact(__file__, artifact_path="reproduction")
            print(f"NDCG@10 = {best_score:.5f} на {best_trees} деревьях. "
                  f"Разница с базой: {best_score - baseline:+.5f}", flush=True)
            return best_score

    study.optimize(objective, n_trials=count)


def save_results(study, output, baseline, baseline_path):
    study.trials_dataframe().to_csv(output / "trials.csv", index=False)
    completed = study.get_trials(states=(TrialState.COMPLETE,))
    if not completed:
        return
    best = study.best_trial
    improvement = best.value - baseline
    winner_path = Path(best.user_attrs["model"]) if improvement > 0 else baseline_path
    temporary = output / "best.tmp"
    shutil.copyfile(winner_path, temporary)
    temporary.replace(output / "best.cbm")
    save_metrics(output / "metrics.json", {
        "baseline_ndcg_at_10": baseline,
        "best_optuna_ndcg_at_10": best.value,
        "delta_vs_baseline": improvement,
        "best_optuna_params": best.params,
        "best_optuna_trees": best.user_attrs["best_trees"],
        "winner": "optuna" if improvement > 0 else "baseline",
        "completed_trials": len(completed),
    })
    print(f"Лучший trial: {best.params}, NDCG@10 = {best.value:.5f}. База: {baseline:.5f}.", flush=True)
    print(f"Лучшая модель: {output / 'best.cbm'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Перебрать четыре настройки CatBoost в Optuna.")
    parser.add_argument("--dataset-dir", type=Path, default=DATASET)
    args = parser.parse_args()
    dataset_dir = args.dataset_dir.resolve()
    source = dataset_dir / "search-features-v1" / "day-4"
    results = json.loads((source / "metrics.json").read_text())
    datasets = json.loads((dataset_dir / "dataset.json").read_text())
    incumbent = results["runs"][results["winner"]]
    baseline_path = Path(incumbent["model"])
    baseline = incumbent["ndcg_at_10"]
    model = CatBoostRanker()
    model.load_model(str(baseline_path))
    features = model.feature_names_

    output = source / "optuna-v1"
    output.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlruns' / 'mlflow.db'}")
    mlflow.set_experiment("avito-search-ranking")
    with (output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Этот тюнинг уже запущен.")
        study = optuna.create_study(
            direction="maximize", study_name="catboost-day-4",
            storage=f"sqlite:///{output / 'optuna.db'}", load_if_exists=True,
        )
        count = queue_trials(study)
        print(f"Данные: {datasets['dataset_version']}. NDCG@10 базы: {baseline:.5f}. "
              f"Осталось запусков: {count}.", flush=True)
        try:
            if count:
                tune(study, count, source, output, datasets, features, baseline)
        finally:
            save_results(study, output, baseline, baseline_path)


if __name__ == "__main__":
    main()
