import argparse
import fcntl
import json
from pathlib import Path

import mlflow
import optuna
import pandas as pd
from catboost import CatBoostRanker, Pool
from optuna.samplers import TPESampler
from optuna.trial import TrialState

from ranking.experiment_search_features import DATASET
from ranking.metrics import ndcg_at_10
from ranking.train import CATEGORICAL, ROOT
from ranking.tune_optuna import save_results


SEED = 42
STARTUP_TRIALS = 5
MAX_TREES = 1400
PATIENCE = 180
EVAL_PERIOD = 50
EVAL_METRIC = "NDCG:top=10;type=Base;denominator=LogPosition"
SEARCH_PARAMETERS = {"depth", "learning_rate", "l2_leaf_reg", "random_strength"}


def resume_interrupted(study):
    waiting = study.get_trials(states=(TrialState.WAITING,))
    for trial in study.get_trials(states=(TrialState.RUNNING,)):
        checkpoint = trial.user_attrs.get("checkpoint_trial", trial.number)
        already_queued = any(queued.user_attrs.get("checkpoint_trial") == checkpoint for queued in waiting)
        if SEARCH_PARAMETERS == trial.params.keys() and not already_queued:
            study.enqueue_trial(trial.params, user_attrs={"checkpoint_trial": checkpoint})
        study.tell(trial.number, state=TrialState.FAIL)


def select_tree_count(model, valid_pool, valid, run):
    tree_count = model.tree_count_
    last_checkpoint = tree_count // EVAL_PERIOD * EVAL_PERIOD
    results = {}
    if last_checkpoint:
        predictions = model.staged_predict(valid_pool, ntree_end=last_checkpoint, eval_period=EVAL_PERIOD)
        for trees, scores in zip(range(EVAL_PERIOD, last_checkpoint + 1, EVAL_PERIOD), predictions, strict=True):
            results[trees] = ndcg_at_10(valid, scores)

    detector_best = model.get_best_iteration()
    extra = {tree_count}
    if detector_best is not None and 0 <= detector_best < tree_count:
        extra.add(detector_best + 1)
    for trees in sorted(extra - results.keys()):
        results[trees] = ndcg_at_10(valid, model.predict(valid_pool, ntree_end=trees))
    for trees, score in sorted(results.items()):
        mlflow.log_metric("ndcg_at_10_by_tree_count", score, step=trees, run_id=run.info.run_id)
    best_trees = max(sorted(results), key=results.__getitem__)
    return best_trees, results[best_trees]


def tune(study, count, source, output, dataset, features, baseline):
    train_columns = [*features, "search_id", "target"]
    train = pd.read_parquet(source / "train.parquet", columns=train_columns)
    train = train.sort_values("search_id", kind="stable")
    pool = Pool(train[features], label=train["target"],
                group_id=train["search_id"], cat_features=CATEGORICAL)
    del train

    valid = pd.read_parquet(source / "validation.parquet")
    valid_rows = len(valid)
    eligible = valid.groupby("search_id", sort=False)["target"].transform("max").gt(0)
    valid = valid.loc[eligible].sort_values("search_id", kind="stable")
    valid_pool = Pool(valid[features], label=valid["target"],
                      group_id=valid["search_id"], cat_features=CATEGORICAL)

    def objective(trial):
        params = {
            "depth": trial.suggest_int("depth", 4, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.012, 0.10, log=True),
            "l2_leaf_reg": trial.suggest_categorical("l2_leaf_reg", [0.0, 0.1, 1.0, 3.0, 10.0]),
            "random_strength": trial.suggest_float("random_strength", 0.1, 2.5, log=True),
        }
        checkpoint = trial.user_attrs.get("checkpoint_trial", trial.number)
        trial.set_user_attr("checkpoint_trial", checkpoint)
        trial_dir = output / f"trial-{checkpoint:03d}"
        trial_dir.mkdir(exist_ok=True)
        print(f"Trial {trial.number}: {params}", flush=True)

        with mlflow.start_run(run_name=f"optuna-tpe-{trial.number:03d}") as run:
            trial.set_user_attr("mlflow_run", run.info.run_id)
            mlflow.log_params({
                **params,
                "dataset_version": dataset["dataset_version"],
                "train_sha256": dataset["train_sha256"],
                "cross_encoder_revision": dataset["cross_encoder_revision"],
                "features": ", ".join(features),
                "validation_day": 4,
                "validation_rows": valid_rows,
                "validation_rows_with_action_in_search": len(valid),
                "train_rows": pool.num_row(),
                "max_trees": MAX_TREES,
                "early_stopping_rounds": PATIENCE,
                "eval_metric": EVAL_METRIC,
                "sampler": "TPE",
                "sampler_seed": SEED,
            })
            model = CatBoostRanker(
                **params, iterations=MAX_TREES, random_seed=0,
                loss_function="YetiRank", eval_metric=EVAL_METRIC, train_dir=str(trial_dir),
            )
            model.fit(
                pool, eval_set=valid_pool, use_best_model=False,
                early_stopping_rounds=PATIENCE, verbose=100,
                save_snapshot=True, snapshot_file=str(trial_dir / "training.cbsnapshot"),
            )
            trained_trees = model.tree_count_
            best_trees, score = select_tree_count(model, valid_pool, valid, run)
            model.shrink(best_trees)
            model_path = trial_dir / "ranker.cbm"
            temporary = model_path.with_suffix(".tmp")
            model.save_model(str(temporary))
            temporary.replace(model_path)
            trial.set_user_attr("best_trees", best_trees)
            trial.set_user_attr("model", str(model_path))
            mlflow.log_metrics({
                "ndcg_at_10": score, "baseline_ndcg_at_10": baseline,
                "delta_vs_baseline": score - baseline,
                "best_trees": best_trees, "trained_trees": trained_trees,
            })
            mlflow.log_artifact(str(model_path), artifact_path="model")
            mlflow.log_artifact(__file__, artifact_path="reproduction")
            print(f"NDCG@10 = {score:.5f} на {best_trees} деревьях. "
                  f"Разница с базой: {score - baseline:+.5f}", flush=True)
            return score

    study.optimize(objective, n_trials=count, n_jobs=1)


def main():
    parser = argparse.ArgumentParser(description="Адаптивный тюнинг CatBoostRanker с Optuna TPE.")
    parser.add_argument("--dataset-dir", type=Path, default=DATASET)
    parser.add_argument("--trials", type=int, default=16, help="Сколько завершённых попыток нужно всего.")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials должен быть положительным")

    root = args.dataset_dir.resolve()
    source = root / "search-features-v1" / "day-4"
    results = json.loads((source / "metrics.json").read_text())
    dataset = json.loads((root / "dataset.json").read_text())
    incumbent = results["runs"][results["winner"]]
    baseline_path = Path(incumbent["model"])
    baseline = incumbent["ndcg_at_10"]
    model = CatBoostRanker().load_model(str(baseline_path))
    features = model.feature_names_
    del model

    output = source / "optuna-tpe-v1"
    output.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlruns' / 'mlflow.db'}")
    mlflow.set_experiment("avito-search-ranking")
    with (output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Этот тюнинг уже запущен.")
        study = optuna.create_study(
            direction="maximize", study_name="catboost-tpe-day-4",
            sampler=TPESampler(seed=SEED, n_startup_trials=STARTUP_TRIALS),
            storage=f"sqlite:///{output / 'optuna.db'}", load_if_exists=True,
        )
        if not study.trials:
            study.enqueue_trial({"depth": 6, "learning_rate": 0.03, "l2_leaf_reg": 0.0, "random_strength": 1.0})
            study.enqueue_trial({"depth": 6, "learning_rate": 0.03, "l2_leaf_reg": 1.0, "random_strength": 1.0})
        resume_interrupted(study)
        completed = len(study.get_trials(states=(TrialState.COMPLETE,)))
        remaining = max(0, args.trials - completed)
        print(f"Данные: {dataset['dataset_version']}. NDCG@10 базы: {baseline:.5f}. "
              f"Завершено {completed}, осталось {remaining}. Результаты: {output}", flush=True)
        try:
            if remaining:
                tune(study, remaining, source, output, dataset, features, baseline)
        finally:
            save_results(study, output, baseline, baseline_path)


if __name__ == "__main__":
    main()
