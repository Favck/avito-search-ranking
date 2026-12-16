import argparse
import fcntl
import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from ranking.experiment_ranker_text import BASE_DATA_SHA256, DAY, match_text
from ranking.metrics import ndcg_at_10
from ranking.train import CATEGORICAL, FEATURES, ROOT


MODEL_ID = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
MODEL_REVISION = "1427fd652930e4ba29e8149678df786c240d8825"
MAX_LENGTH = 96
CHUNK_SIZE = 20_000
TEXT_COLUMNS = ["query", "title"]
KEY = ["search_id", "item_id"]
SCORE = "cross_encoder_score"
ALL_FEATURES = FEATURES + ["query_word_coverage", SCORE]
PREVIOUS_NDCG = 0.2907043645639603


class CrossEncoder:
    def __init__(self, path, device, batch_size, local_files_only=False):
        self.path = path
        self.device = device
        self.batch_size = batch_size
        self.local_files_only = local_files_only
        self.model = None

    def predict(self, pairs):
        import torch

        if self.model is None:
            from huggingface_hub import snapshot_download
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            if not self.local_files_only:
                snapshot_download(
                    MODEL_ID, revision=MODEL_REVISION, local_dir=self.path,
                    allow_patterns=["config.json", "model.safetensors", "tokenizer*.json",
                                    "special_tokens_map.json", "*.model"],
                )
            self.tokenizer = AutoTokenizer.from_pretrained(self.path, local_files_only=self.local_files_only)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.path, use_safetensors=True, local_files_only=self.local_files_only,
                attn_implementation="eager" if self.device == "mps" else "sdpa",
            ).to(self.device).eval()
            if self.model.config.num_labels != 1:
                raise ValueError("Ожидался один логит релевантности для каждой пары.")

        scores = []
        with torch.inference_mode():
            for start in range(0, len(pairs), self.batch_size):
                batch = pairs.iloc[start:start + self.batch_size]
                tokens = self.tokenizer(
                    batch["query"].tolist(), batch["title"].tolist(),
                    padding=True, pad_to_multiple_of=8, truncation=True,
                    max_length=MAX_LENGTH, return_tensors="pt",
                ).to(self.device)
                logits = self.model(**tokens).logits.squeeze(-1)
                scores.extend(logits.float().cpu().tolist())
        scores = np.asarray(scores, dtype=np.float32)
        if not np.isfinite(scores).all():
            raise ValueError("Cross-encoder вернул неконечные скоры.")
        return scores


def add_features(frame, encoder, extra_columns=("day", "target")):
    pairs = frame[TEXT_COLUMNS].apply(lambda column: column.str.strip())
    available = pairs.notna().all(axis=1) & pairs.fillna("").ne("").all(axis=1)
    observed = pairs.loc[available]
    unique = observed.drop_duplicates()
    frame[SCORE] = np.full(len(frame), np.nan, dtype=np.float32)
    frame["query_word_coverage"] = np.full(len(frame), np.nan, dtype=np.float32)
    if not unique.empty:
        index = pd.MultiIndex.from_frame(unique)
        scores = pd.Series(encoder.predict(unique), index=index, dtype=np.float32)
        coverage = pd.Series(
            [match_text(query, title)[0] for query, title in unique.itertuples(index=False, name=None)],
            index=index, dtype=np.float32,
        )
        observed_index = pd.MultiIndex.from_frame(observed)
        frame.loc[available, SCORE] = scores.reindex(observed_index).to_numpy()
        frame.loc[available, "query_word_coverage"] = coverage.reindex(observed_index).to_numpy()
    frame[CATEGORICAL] = frame[CATEGORICAL].fillna("unknown")
    return frame[[*KEY, *extra_columns, *ALL_FEATURES]]


def save_split(csv_path, directory, encoder, validation):
    directory.mkdir(exist_ok=True)
    complete = directory / "_SUCCESS"
    if complete.exists():
        return

    extra_columns = ("day", "target") if validation is not None else ()
    dtype = {column: "str" for column in [*KEY, *TEXT_COLUMNS, *CATEGORICAL]}
    reader = pd.read_csv(
        csv_path, usecols=[*KEY, *extra_columns, *FEATURES, *TEXT_COLUMNS],
        dtype=dtype, chunksize=CHUNK_SIZE,
    )
    for number, chunk in enumerate(reader):
        part = directory / f"part-{number:05d}.parquet"
        if part.exists():
            continue
        if validation is not None:
            mask = chunk["day"].eq(DAY) if validation else chunk["day"].lt(DAY)
            chunk = chunk.loc[mask].copy()
        if not chunk.empty:
            temporary = part.with_suffix(".tmp")
            add_features(chunk, encoder, extra_columns).to_parquet(temporary, index=False)
            temporary.replace(part)
        if number % 5 == 0:
            print(f"{directory.name}: обработано {number + 1} блоков CSV", flush=True)
    if not any(directory.glob("*.parquet")):
        raise ValueError(f"В {directory.name} нет строк. Проверь колонку day.")
    complete.touch()


def save_metrics(path, metrics):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(metrics, indent=2) + "\n")
    temporary.replace(path)


def run(csv_path, output, encoder, setup, cross_encoder_only):
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlruns' / 'mlflow.db'}")
    mlflow.set_experiment("avito-search-ranking")
    run_name = "minilm-score" if cross_encoder_only else "catboost-ranker-minilm"
    with mlflow.start_run(run_name=run_name) as active_run:
        mlflow.log_params(setup)
        mlflow.log_artifact(__file__, artifact_path="reproduction")
        for source in ["ranking/experiment_ranker_text.py", "ranking/train.py", "ranking/metrics.py", "requirements.txt"]:
            mlflow.log_artifact(str(ROOT / source), artifact_path="reproduction")

        save_split(csv_path, output / "validation", encoder, validation=True)
        valid = pd.read_parquet(output / "validation")
        # Пропуски для самостоятельного скора идут в конец, а CatBoost получит NaN.
        metrics = {
            "pctr_ndcg_at_10": ndcg_at_10(valid, valid["pctr"]),
            "cross_encoder_ndcg_at_10": ndcg_at_10(valid, valid[SCORE].fillna(-np.inf)),
            "cross_encoder_coverage": float(valid[SCORE].notna().mean()),
        }
        mlflow.log_metrics(metrics)
        encoder_metrics = output / "cross_encoder_metrics.json"
        save_metrics(encoder_metrics, metrics)
        mlflow.log_artifact(str(encoder_metrics))
        print(f"NDCG@10 cross-encoder: {metrics['cross_encoder_ndcg_at_10']:.5f}", flush=True)
        print(f"NDCG@10 pctr: {metrics['pctr_ndcg_at_10']:.5f}", flush=True)
        print(f"Доля показов со скором cross-encoder: {metrics['cross_encoder_coverage']:.2%}", flush=True)
        if cross_encoder_only:
            return

        save_split(csv_path, output / "train", encoder, validation=False)
        encoder.model = None
        if encoder.device == "mps":
            import torch
            torch.mps.empty_cache()

        model = CatBoostRanker()
        model_path = output / "ranker.cbm"
        if model_path.exists():
            model.load_model(str(model_path))
        else:
            train = pd.read_parquet(output / "train").sort_values("search_id", kind="stable")
            print(f"Обучаю CatBoostRanker на {len(train):,} показах.", flush=True)
            pool = Pool(train[ALL_FEATURES], label=train["target"],
                        group_id=train["search_id"], cat_features=CATEGORICAL)
            del train
            model.fit(pool, verbose=100)
            del pool
            temporary = model_path.with_suffix(".tmp")
            model.save_model(str(temporary))
            temporary.replace(model_path)
        mlflow.log_params(model.get_all_params())
        mlflow.log_artifact(str(model_path))

        scores = model.predict(valid[ALL_FEATURES])
        ndcg = ndcg_at_10(valid, scores)
        metrics["ndcg_at_10"] = ndcg
        metrics["delta_vs_pctr"] = ndcg - metrics["pctr_ndcg_at_10"]
        metrics["delta_vs_cross_encoder"] = ndcg - metrics["cross_encoder_ndcg_at_10"]
        if setup["train_sha256"] == BASE_DATA_SHA256:
            metrics["previous_text_ranker_ndcg_at_10"] = PREVIOUS_NDCG
            metrics["delta_vs_previous_text_ranker"] = ndcg - PREVIOUS_NDCG
            print(f"Разница с предыдущим ранкером ({PREVIOUS_NDCG:.5f}): {ndcg - PREVIOUS_NDCG:+.5f}", flush=True)
        predictions = valid[[*KEY, "target", "pctr", SCORE]].assign(catboost_score=scores)
        predictions.to_parquet(output / "validation_predictions.tmp", index=False)
        (output / "validation_predictions.tmp").replace(output / "validation_predictions.parquet")
        save_metrics(output / "metrics.json", metrics)
        mlflow.log_artifact(str(output / "metrics.json"))
        mlflow.log_metrics(metrics)
        print(f"NDCG@10 CatBoostRanker: {ndcg:.5f}", flush=True)
        print(f"MLflow run: {active_run.info.run_id}\nМодель и датасеты: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Сравнить MiniLM, pctr и CatBoostRanker по NDCG@10.")
    parser.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cross-encoder-only", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size должен быть положительным")

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    try:
        import torch
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        parser.error("Установи PyTorch: python -m pip install torch==2.10.0")
    torch.set_num_threads(4)
    mps_available = torch.backends.mps.is_available()
    device = ("mps" if mps_available else "cpu") if args.device == "auto" else args.device
    if device == "mps":
        if not mps_available:
            parser.error("MPS недоступен. Запусти с --device cpu.")
        torch.mps.set_per_process_memory_fraction(0.35)

    csv_path = ROOT / "data" / "train.csv.gz"
    with csv_path.open("rb") as stream:
        dataset_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    setup = {
        "train_sha256": dataset_hash,
        "dataset_version": f"avito-train-{dataset_hash[:12]}",
        "feature_dataset_schema": 1,
        "validation_day": DAY,
        "cross_encoder": MODEL_ID,
        "cross_encoder_revision": MODEL_REVISION,
        "max_length": MAX_LENGTH,
        "device": device,
        "batch_size": args.batch_size,
        "csv_chunk_size": CHUNK_SIZE,
        "torch_version": version("torch"),
        "transformers_version": version("transformers"),
        "tokenizers_version": version("tokenizers"),
        "catboost_version": version("catboost"),
        "pandas_version": version("pandas"),
        "features": ", ".join(ALL_FEATURES),
    }
    fingerprint = hashlib.sha256(json.dumps(setup, sort_keys=True).encode()).hexdigest()[:10]
    output = ROOT / "data" / "cross-encoder" / f"{setup['dataset_version']}-minilm-{fingerprint}"
    output.mkdir(parents=True, exist_ok=True)
    (ROOT / "mlruns").mkdir(exist_ok=True)
    print(f"Датасет: {setup['dataset_version']}. Устройство: {device}.\nРезультаты: {output}", flush=True)
    with (output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Эксперимент с этими настройками уже запущен.")
        (output / "dataset.json").write_text(json.dumps(setup, indent=2) + "\n")
        encoder = CrossEncoder(output / "cross_encoder", device, args.batch_size)
        run(csv_path, output, encoder, setup, args.cross_encoder_only)


if __name__ == "__main__":
    main()
