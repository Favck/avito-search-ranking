import argparse
import fcntl
import json
from pathlib import Path

import pandas as pd
from catboost import CatBoostRanker, Pool

from ranking.experiment_cross_encoder import ALL_FEATURES, SCORE, save_metrics
from ranking.metrics import ndcg_at_10
from ranking.train import CATEGORICAL, ROOT


DATASET = ROOT / "data/cross-encoder/avito-train-fa744dbefb70-minilm-d2636da0f8"
WORDS_ONLY = [name for name in ALL_FEATURES if name != SCORE]
SEARCH_FEATURES = ["pctr_rank_pct", "price_vs_search_median"]


def add_search_features(frame):
    searches = frame.groupby("search_id", sort=False)
    frame["pctr_rank_pct"] = searches["pctr"].rank(pct=True)
    median = searches["price"].transform("median")
    frame["price_vs_search_median"] = frame["price"] / median.where(median > 0)


def save_parquet(frame, path):
    if not path.exists():
        temporary = path.with_suffix(".tmp")
        frame.to_parquet(temporary, index=False)
        temporary.replace(path)


def evaluate(name, features, train, valid, model_path, day, dataset, pctr):
    import mlflow

    with mlflow.start_run(run_name=f"catboost-{name}-day-{day}") as run:
        mlflow.log_params({
            "dataset_version": dataset["dataset_version"],
            "train_sha256": dataset["train_sha256"],
            "cross_encoder_revision": dataset["cross_encoder_revision"],
            "validation_day": day,
            "features": ", ".join(features),
            "train_rows": len(train),
            "validation_rows": len(valid),
        })
        model = CatBoostRanker()
        if model_path.exists():
            print(f"{name}, день {day}: загружаю {model_path.name}.", flush=True)
            model.load_model(str(model_path))
            if model.feature_names_ != features:
                raise ValueError(f"Признаки в сохранённой модели {model_path} не совпадают.")
        else:
            print(f"{name}, день {day}: обучаю на {len(train):,} показах.", flush=True)
            pool = Pool(train[features], label=train["target"],
                        group_id=train["search_id"], cat_features=CATEGORICAL)
            model.fit(pool, verbose=100)
            del pool
            temporary = model_path.with_suffix(".tmp")
            model.save_model(str(temporary))
            temporary.replace(model_path)

        score = ndcg_at_10(valid, model.predict(valid[features]))
        mlflow.log_params(model.get_all_params())
        mlflow.log_metrics({
            "ndcg_at_10": score, "pctr_ndcg_at_10": pctr, "delta_vs_pctr": score - pctr,
        })
        mlflow.log_artifact(str(model_path), artifact_path="model")
        mlflow.log_artifact(__file__, artifact_path="reproduction")
        print(f"{name}, день {day}: NDCG@10 = {score:.5f}", flush=True)
        return {"ndcg_at_10": score, "model": str(model_path), "mlflow_run": run.info.run_id}


def check_day_four(dataset_dir, output, train, valid, dataset):
    day_dir = output / "day-4"
    day_dir.mkdir(exist_ok=True)
    pctr = ndcg_at_10(valid, valid["pctr"])
    print(f"День 4, pctr: {pctr:.5f}", flush=True)
    words = evaluate("word-coverage", WORDS_ONLY, train, valid,
                     day_dir / "word-coverage.cbm", 4, dataset, pctr)
    minilm = evaluate("minilm", ALL_FEATURES, train, valid,
                      dataset_dir / "ranker.cbm", 4, dataset, pctr)
    minilm_gain = minilm["ndcg_at_10"] - words["ndcg_at_10"]
    print(f"Вклад MiniLM на дне 4: {minilm_gain:+.5f}", flush=True)

    parent_name, parent_features = ("minilm", ALL_FEATURES) if minilm_gain > 0 else ("word-coverage", WORDS_ONLY)
    add_search_features(train)
    add_search_features(valid)
    save_parquet(train, day_dir / "train.parquet")
    save_parquet(valid, day_dir / "validation.parquet")
    new_features = parent_features + SEARCH_FEATURES
    name = f"{parent_name}-search-features"
    relative = evaluate(name, new_features, train, valid, day_dir / f"{name}.cbm", 4, dataset, pctr)

    runs = {"word-coverage": words, "minilm": minilm, name: relative}
    best = max(runs, key=lambda variant: runs[variant]["ndcg_at_10"])
    group_gain = relative["ndcg_at_10"] - runs[parent_name]["ndcg_at_10"]
    best_features = {"word-coverage": WORDS_ONLY, "minilm": ALL_FEATURES, name: new_features}[best]
    save_metrics(day_dir / "metrics.json", {
        "dataset_version": dataset["dataset_version"],
        "pctr_ndcg_at_10": pctr,
        "delta_from_minilm": minilm_gain,
        "delta_from_search_features": group_gain,
        "search_features_parent": parent_name,
        "winner": best,
        "runs": runs,
    })
    print(f"Вклад двух признаков выдачи: {group_gain:+.5f}", flush=True)
    print(f"Лучший вариант дня 4: {best} ({runs[best]['ndcg_at_10']:.5f})", flush=True)
    return best, best_features


def check_day_three(output, data, dataset, winner, features):
    day_dir = output / "day-3"
    day_dir.mkdir(exist_ok=True)
    valid = data.loc[data["day"] == 3]
    train = data.loc[data["day"] < 3]
    pctr = ndcg_at_10(valid, valid["pctr"])
    print(f"День 3, pctr: {pctr:.5f}", flush=True)
    result = evaluate(winner, features, train, valid, day_dir / f"{winner}.cbm", 3, dataset, pctr)
    runs = {winner: result}
    if winner != "minilm":
        runs["minilm"] = evaluate("minilm", ALL_FEATURES, train, valid,
                                 day_dir / "minilm.cbm", 3, dataset, pctr)
        delta = result["ndcg_at_10"] - runs["minilm"]["ndcg_at_10"]
        print(f"Разница победителя с MiniLM на дне 3: {delta:+.5f}", flush=True)
    save_metrics(day_dir / "metrics.json", {
        "dataset_version": dataset["dataset_version"],
        "pctr_ndcg_at_10": pctr,
        "winner_from_day_4": winner,
        "runs": runs,
    })


def main():
    import mlflow

    parser = argparse.ArgumentParser(description="Проверить вклад MiniLM и признаков внутри выдачи.")
    parser.add_argument("--dataset-dir", type=Path, default=DATASET)
    parser.add_argument("--check-day-3", action="store_true")
    args = parser.parse_args()
    dataset_dir = args.dataset_dir.resolve()
    required = ["dataset.json", "train/_SUCCESS", "validation/_SUCCESS", "ranker.cbm"]
    if any(not (dataset_dir / name).is_file() for name in required):
        parser.error(f"Ожидается завершённый эксперимент MiniLM в {dataset_dir}")

    dataset = json.loads((dataset_dir / "dataset.json").read_text())
    output = dataset_dir / "search-features-v1"
    output.mkdir(exist_ok=True)
    (ROOT / "mlruns").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlruns' / 'mlflow.db'}")
    mlflow.set_experiment("avito-search-ranking")
    with (output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Этот эксперимент уже запущен.")
        print(f"Датасет: {dataset['dataset_version']}\nРезультаты: {output}", flush=True)
        train = pd.read_parquet(dataset_dir / "train").sort_values("search_id", kind="stable")
        valid = pd.read_parquet(dataset_dir / "validation")
        winner, features = check_day_four(dataset_dir, output, train, valid, dataset)
        del valid
        if args.check_day_3:
            check_day_three(output, train, dataset, winner, features)


if __name__ == "__main__":
    main()
