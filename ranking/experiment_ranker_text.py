import hashlib
import platform
import re
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from ranking.metrics import ndcg_at_10
from ranking.train import CATEGORICAL, FEATURES, ROOT


DAY = 4
SEED = 42
WORDS = re.compile(r"[^\W_]+")
NUMBERS = re.compile(r"\d+")
TEXT_FEATURES = ["query_word_coverage", "query_phrase_match", "query_numbers_match"]
ALL_FEATURES = FEATURES + TEXT_FEATURES

# Результат исходного ранкера на этом датасете и на дне 4.
BASE_DATA_SHA256 = "fa744dbefb700509a3905f1f2f768541f71368846681ffa4083a590fe2b467d8"
BASE_RANKER_NDCG = 0.27733318524446715


def match_text(query, title):
    if pd.isna(query) or pd.isna(title):
        return (np.nan, np.nan, np.nan)

    query = query.casefold().replace("ё", "е")
    title = title.casefold().replace("ё", "е")
    query_words = WORDS.findall(query)
    title_words = WORDS.findall(title)
    if not query_words or not title_words:
        return (np.nan, np.nan, np.nan)

    words = set(query_words)
    coverage = len(words.intersection(title_words)) / len(words)
    phrase_match = f" {' '.join(query_words)} " in f" {' '.join(title_words)} "
    numbers = set(NUMBERS.findall(query))
    numbers_match = numbers.issubset(NUMBERS.findall(title)) if numbers else np.nan
    return coverage, phrase_match, numbers_match


def read_feature_chunks(path, extra_columns=()):
    for chunk in pd.read_csv(
        path,
        usecols=["search_id", "item_id", "query", "title", *FEATURES, *extra_columns],
        dtype={column: "str" for column in ["search_id", "item_id", "query", "title", *CATEGORICAL]},
        chunksize=100_000,
    ):
        text = chunk.pop("query"), chunk.pop("title")
        chunk[TEXT_FEATURES] = np.asarray([match_text(q, t) for q, t in zip(*text)], dtype=np.float32)
        chunk[CATEGORICAL] = chunk[CATEGORICAL].fillna("unknown")
        yield chunk


def load_data(path):
    train_chunks, valid_chunks = [], []
    for chunk in read_feature_chunks(path, extra_columns=("day", "target")):
        day = chunk.pop("day")
        train_chunks.append(chunk.loc[day < DAY])
        valid_chunks.append(chunk.loc[day == DAY])

    train = pd.concat(train_chunks, ignore_index=True).sort_values("search_id", kind="stable")
    valid = pd.concat(valid_chunks, ignore_index=True)
    return train, valid


def text_importance(model, valid, ndcg):
    # Меняем по одному признаку. Перемешивание идёт отдельно внутри каждой выдачи.
    columns = valid[ALL_FEATURES]
    groups = valid["search_id"]
    result = {}
    for name in TEXT_FEATURES:
        rng = np.random.default_rng(SEED)
        shuffled = valid[name].groupby(groups, sort=False).transform(
            lambda values: rng.permutation(values.to_numpy())
        )
        scores = model.predict(columns.assign(**{name: shuffled}))
        result[name] = ndcg - ndcg_at_10(valid, scores)
    return pd.Series(result, name="delta_ndcg_when_shuffled")


def main():
    import mlflow

    path = ROOT / "data" / "train.csv.gz"
    with path.open("rb") as stream:
        dataset_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    dataset_version = f"avito-train-{dataset_hash[:12]}"
    print(f"Датасет: {dataset_version}\nSHA-256: {dataset_hash}", flush=True)

    train, valid = load_data(path)
    baseline = ndcg_at_10(valid, valid["pctr"])
    train_rows = len(train)
    print(f"Дни 0–3: {train_rows:,} строк, день 4: {len(valid):,} строк.", flush=True)
    print(f"NDCG@10 pctr: {baseline:.5f}", flush=True)

    runs_dir = ROOT / "mlruns"
    runs_dir.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{runs_dir / 'mlflow.db'}")
    mlflow.set_experiment("avito-search-ranking")

    with mlflow.start_run(run_name="catboost-ranker-text") as run:
        mlflow.log_params({
            "dataset_version": dataset_version,
            "train_sha256": dataset_hash,
            "validation_day": DAY,
            "train_rows": train_rows,
            "validation_rows": len(valid),
            "importance_seed": SEED,
            "features": ", ".join(ALL_FEATURES),
            "python_version": platform.python_version(),
        })
        for source in [Path(__file__), ROOT / "ranking/train.py", ROOT / "ranking/metrics.py", ROOT / "requirements.txt"]:
            mlflow.log_artifact(str(source), artifact_path="reproduction")

        pool = Pool(train[ALL_FEATURES], label=train["target"],
                    group_id=train["search_id"], cat_features=CATEGORICAL)
        del train
        model = CatBoostRanker()
        model.fit(pool, verbose=100)
        del pool
        mlflow.log_params(model.get_all_params())
        ndcg = ndcg_at_10(valid, model.predict(valid[ALL_FEATURES]))
        metrics = {"ndcg_at_10": ndcg, "pctr_ndcg_at_10": baseline, "delta_vs_pctr": ndcg - baseline}
        print(f"NDCG@10 ранкера с текстом: {ndcg:.5f}", flush=True)
        if dataset_hash == BASE_DATA_SHA256:
            metrics["base_ranker_ndcg_at_10"] = BASE_RANKER_NDCG
            metrics["delta_vs_base_ranker"] = ndcg - BASE_RANKER_NDCG
            print(f"Ранкер без текста: {BASE_RANKER_NDCG:.5f}. Разница: {ndcg - BASE_RANKER_NDCG:+.5f}", flush=True)
        mlflow.log_metrics(metrics)

        importance = pd.Series(
            model.get_feature_importance(type="PredictionValuesChange"),
            index=ALL_FEATURES, name="prediction_values_change",
        ).sort_values(ascending=False)
        print("\nВажность всех признаков по CatBoost")
        print(importance.to_string(float_format=lambda value: f"{value:.4f}"))
        mlflow.log_text(importance.to_csv(), "feature_importance.csv")

        print("\nПадение NDCG@10 при перемешивании текстового признака", flush=True)
        changes = text_importance(model, valid, ndcg)
        print(changes.to_string(float_format=lambda value: f"{value:+.6f}"))
        mlflow.log_text(changes.to_csv(), "text_permutation_importance.csv")
        mlflow.log_metrics({f"permutation_delta_{name}": float(value) for name, value in changes.items()})
        print(f"MLflow run={run.info.run_id}", flush=True)


if __name__ == "__main__":
    main()
