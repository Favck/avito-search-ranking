import argparse
import hashlib
import platform
from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker, Pool

from ranking.metrics import ndcg_at_10


ROOT = Path(__file__).resolve().parents[1]
FEATURES = [
    "pctr",
    "price",
    "item_age_days",
    "category",
    "location_id",
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]
CATEGORICAL = ["category", "location_id"]


def train_and_predict(kind, train, valid):
    train_features = train[FEATURES]
    valid_features = valid[FEATURES]
    if kind == "classifier":
        model = CatBoostClassifier()
        model.fit(train_features, train["target"], cat_features=CATEGORICAL)
        # Средний ожидаемый target: P(открытие без контакта) + 3 * P(контакт).
        scores = model.predict_proba(valid_features) @ model.classes_.astype(float)
        return model, scores

    # Строки одной выдачи должны идти подряд, поэтому train отсортирован по search_id.
    train_pool = Pool(
        train_features,
        label=train["target"],
        group_id=train["search_id"],
        cat_features=CATEGORICAL,
    )
    model = CatBoostRanker()
    model.fit(train_pool)
    return model, model.predict(valid_features)


def main():
    import mlflow

    parser = argparse.ArgumentParser(description="Сравнить CatBoost и pctr по NDCG@10.")
    parser.add_argument("--model", choices=["both", "classifier", "ranker"], default="both")
    args = parser.parse_args()

    train_path = ROOT / "data" / "train.csv.gz"
    with train_path.open("rb") as stream:
        dataset_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    data = pd.read_csv(
        train_path,
        usecols=["search_id", "item_id", "day", "target", *FEATURES],
        dtype={column: "str" for column in ["search_id", "item_id", *CATEGORICAL]},
    )
    data[CATEGORICAL] = data[CATEGORICAL].fillna("unknown")
    valid_day = int(data["day"].max())
    valid = data.loc[data["day"] == valid_day]
    train = data.loc[data["day"] < valid_day].sort_values("search_id", kind="stable")
    del data
    baseline = ndcg_at_10(valid, valid["pctr"])
    print(f"День валидации: {valid_day}, NDCG@10 для pctr: {baseline:.5f}", flush=True)

    runs_dir = ROOT / "mlruns"
    runs_dir.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{runs_dir / 'mlflow.db'}")
    mlflow.set_experiment("avito-search-ranking")

    models = ["classifier", "ranker"] if args.model == "both" else [args.model]
    for kind in models:
        with mlflow.start_run(run_name=f"catboost-{kind}") as run:
            mlflow.log_params({
                "python_version": platform.python_version(),
                "architecture": platform.machine(),
                "train_sha256": dataset_hash,
                "validation_day": valid_day,
                "train_rows": len(train),
                "validation_rows": len(valid),
                "features": ", ".join(FEATURES),
            })
            for source in ["ranking/train.py", "ranking/metrics.py", "requirements.txt"]:
                mlflow.log_artifact(str(ROOT / source), artifact_path="reproduction")
            mlflow.log_metric("pctr_ndcg_at_10", baseline)

            print(f"Обучаю {kind}, MLflow run={run.info.run_id}", flush=True)
            model, scores = train_and_predict(kind, train, valid)
            mlflow.log_params(model.get_all_params())
            score = ndcg_at_10(valid, scores)
            mlflow.log_metrics({
                "ndcg_at_10": score,
                "delta_vs_pctr": score - baseline,
            })
            print(f"{kind}: NDCG@10={score:.5f}, MLflow run={run.info.run_id}", flush=True)


if __name__ == "__main__":
    main()
