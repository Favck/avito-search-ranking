import argparse
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import pandas as pd

from ranking.metrics import ndcg_at_10


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "data" / "tdecision"
MODEL_REVISION = "03bbed48a65b0df9afcba4e767935ca888fa46e3"
WEIGHTS = "T-Decision-1-0.8B-Q4_K_M.gguf"
VALIDATION_DAY = 4
SEED = 42
FEATURES = {
    "query": "Поисковый запрос",
    "title": "Заголовок объявления",
    "price": "Цена",
    "item_age_days": "Возраст объявления в днях",
    "category": "Код категории",
    "location_id": "Код локации",
    "user_views_7d": "Всего просмотров покупателя за 7 дней",
    "user_item_views_7d": "Просмотры этого объявления за 7 дней",
    "user_logcat_views_7d": "Просмотры в той же категории за 7 дней",
}


def load_sample(path, count):
    search_ids = set()
    for chunk in pd.read_csv(
        path, usecols=["search_id", "day"], dtype={"search_id": str}, chunksize=50_000
    ):
        search_ids.update(chunk.loc[chunk["day"] == VALIDATION_DAY, "search_id"])
    chosen = pd.Series(sorted(search_ids)).sample(n=count, random_state=SEED)

    sample = []
    for chunk in pd.read_csv(
        path, usecols=["search_id", "item_id", "day", "target", "pctr", *FEATURES],
        dtype={"search_id": str, "item_id": str}, chunksize=50_000,
    ):
        keep = (chunk["day"] == VALIDATION_DAY) & chunk["search_id"].isin(chosen)
        sample.append(chunk.loc[keep])
    return pd.concat(sample, ignore_index=True).sort_values(["search_id", "item_id"])


def save_progress(path, scores):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(scores))
    temporary.replace(path)


def predict(client, values):
    # В запрос отправляем только признаки из FEATURES.
    state = {
        label: (str(value)[:240] if pd.notna(value) else "нет данных")
        for label, value in zip(FEATURES.values(), values)
    }
    request = {
        "state": json.dumps(state, ensure_ascii=False),
        "questions": {
            "action": {
                "type": "choice",
                "instructions": (
                    "Какое действие покупатель совершит в течение 24 часов "
                    "после показа этого объявления в результатах поиска?"
                ),
                "criteria": {
                    "0": "Не откроет карточку и не свяжется с продавцом",
                    "1": "Откроет карточку, но не свяжется с продавцом",
                    "3": "Свяжется с продавцом, например начнёт чат или откроет номер телефона",
                },
            },
        },
    }
    probabilities = client.decide(request)["answers"]["action"]["probabilities"]
    return probabilities["1"] + 3 * probabilities["3"]


def main():
    parser = argparse.ArgumentParser(description="Сравнить T‑Decision и pctr по NDCG@10.")
    parser.add_argument("--searches", type=int, default=200)
    args = parser.parse_args()
    if args.searches < 1:
        parser.error("--searches должен быть положительным")

    sys.path.insert(0, str(MODEL_DIR / "src"))
    from tdecision_adapter import TDecisionClient

    train_path = ROOT / "data" / "train.csv.gz"
    sample = load_sample(train_path, args.searches)
    baseline = ndcg_at_10(sample, sample["pctr"])
    eligible = sample.loc[sample["target"] > 0, "search_id"].nunique()
    contacts = sample.loc[sample["target"] == 3, "search_id"].nunique()
    print(f"{args.searches} выдач, {len(sample)} показов, {eligible} выдач с действием, "
          f"{contacts} с контактом. NDCG@10 pctr = {baseline:.5f}", flush=True)

    runs_dir = ROOT / "mlruns"
    runs_dir.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{runs_dir / 'mlflow.db'}")
    mlflow.set_experiment("avito-search-ranking")

    with train_path.open("rb") as stream:
        train_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    progress = runs_dir / f"tdecision-{args.searches}-{train_hash[:12]}-{code_hash[:12]}.json"
    scores = json.loads(progress.read_text()) if progress.exists() else []
    if scores:
        print(f"Продолжаю с {len(scores)} сохранённых скоров.", flush=True)

    with mlflow.start_run(run_name=f"tdecision-0.8b-q4-{args.searches}") as run:
        mlflow.log_params({
            "model_revision": MODEL_REVISION,
            "weights": WEIGHTS,
            "llama_build": "b13335",
            "httpx_version": version("httpx"),
            "transformers_version": version("transformers"),
            "tokenizers_version": version("tokenizers"),
            "seed": SEED,
            "validation_day": VALIDATION_DAY,
            "searches": args.searches,
            "rows": len(sample),
            "eligible_searches": eligible,
            "searches_with_contact": contacts,
            "train_sha256": train_hash,
            "resumed_scores": len(scores),
        })
        mlflow.log_artifact(__file__, artifact_path="reproduction")
        mlflow.log_metric("pctr_ndcg_at_10", baseline)

        client = TDecisionClient(
            url="http://127.0.0.1:30000",
            model_path=str(MODEL_DIR / "tokenizer"),
            backend="llama",
        )
        try:
            remaining = sample.iloc[len(scores):][list(FEATURES)]
            for number, values in enumerate(remaining.itertuples(index=False, name=None), len(scores) + 1):
                scores.append(predict(client, values))
                if number % 100 == 0:
                    save_progress(progress, scores)
                if number % 250 == 0:
                    print(f"Готово {number}/{len(sample)} показов", flush=True)
        finally:
            save_progress(progress, scores)
            client.close()

        score = ndcg_at_10(sample, scores)
        mlflow.log_metrics({"ndcg_at_10": score, "delta_vs_pctr": score - baseline})
        with TemporaryDirectory() as folder:
            predictions = Path(folder) / "predictions.csv"
            sample[["search_id", "item_id", "target", "pctr"]].assign(score=scores).to_csv(
                predictions, index=False
            )
            mlflow.log_artifact(str(predictions))
        progress.unlink(missing_ok=True)
        print(f"T-Decision: NDCG@10={score:.5f}, разница={score - baseline:+.5f}, "
              f"MLflow run={run.info.run_id}", flush=True)


if __name__ == "__main__":
    main()
