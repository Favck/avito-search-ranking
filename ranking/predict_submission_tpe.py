import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
from catboost import CatBoostRanker, Pool

from ranking.download_data import ensure_data
from ranking.experiment_cross_encoder import ALL_FEATURES, CrossEncoder, KEY, MODEL_REVISION, save_metrics, save_split
from ranking.experiment_search_features import DATASET, SEARCH_FEATURES, add_search_features
from ranking.predict_submission import write_submission
from ranking.train import CATEGORICAL, ROOT


FEATURES = ALL_FEATURES + SEARCH_FEATURES
REFIT_PARAMS = {
    "loss_function": "YetiRank",
    "depth": 4,
    "learning_rate": 0.09663340029,
    "l2_leaf_reg": 3,
    "random_strength": 0.1066568503,
    "random_seed": 0,
    "iterations": 929,
}
BATCH_SIZE = 32


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def refit(train_paths, output):
    model_path = output / "ranker.cbm"
    if model_path.exists():
        return CatBoostRanker().load_model(str(model_path))

    train = pd.concat(
        [pd.read_parquet(path) for path in train_paths], ignore_index=True,
    ).sort_values("search_id", kind="stable")
    if "pctr_rank_pct" not in train.columns:
        add_search_features(train)
    print(f"Обучаю итоговый ранкер: {len(train):,} показов, {REFIT_PARAMS['iterations']} деревьев.", flush=True)

    pool = Pool(train[FEATURES], label=train["target"],
                group_id=train["search_id"], cat_features=CATEGORICAL)
    del train
    fitted = CatBoostRanker(**REFIT_PARAMS, train_dir=str(output))
    fitted.fit(pool, verbose=100, save_snapshot=True, snapshot_file=str(output / "refit.cbsnapshot"))
    temporary = model_path.with_suffix(".tmp")
    fitted.save_model(str(temporary))
    temporary.replace(model_path)
    return fitted


def cached_train_paths(dataset_dir, train_hash):
    profile = dataset_dir / "dataset.json"
    if not profile.is_file():
        return []
    dataset = json.loads(profile.read_text())
    if (dataset["train_sha256"], dataset["cross_encoder_revision"]) != (train_hash, MODEL_REVISION):
        return []

    source = dataset_dir / "search-features-v1/day-4"
    augmented = [source / name for name in ("train.parquet", "validation.parquet")]
    if all(path.is_file() for path in augmented):
        return augmented
    raw = [dataset_dir / name for name in ("train", "validation")]
    return raw if all((path / "_SUCCESS").is_file() for path in raw) else []


def pack(output, test_path):
    text = output / "submission-top10.txt"
    if not text.exists():
        subprocess.run(
            [sys.executable, str(ROOT / "pack_submission.py"), str(output / "submission.csv"),
             "--candidates", str(test_path), "--output", str(text)],
            check=True,
        )
    print(f"Файл для Stepik: {text}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Собрать submission-top10.txt для лучшего ранкера TPE.")
    parser.add_argument("--dataset-dir", type=Path, default=DATASET)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/submission-ranker-tpe")
    args = parser.parse_args()
    dataset_dir = args.dataset_dir.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)

    test_path = ROOT / "data/test.csv.gz"
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ensure_data()
        manifest = output / "dataset.json"
        previous = json.loads(manifest.read_text()) if manifest.exists() else {}
        test_hash = sha256(test_path)
        if previous.get("test_sha256", test_hash) != test_hash:
            parser.error("Изменился тестовый датасет. Укажи другую папку через --output-dir.")
        if (output / "submission.csv").exists():
            pack(output, test_path)
            return

        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        import torch

        torch.set_num_threads(4)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if torch.backends.mps.is_available():
            device = "mps"
        if device == "mps":
            torch.mps.set_per_process_memory_fraction(0.35)
        train_path = ROOT / "data/train.csv.gz"
        train_hash = sha256(train_path)
        metadata = {
            "dataset_version": f"avito-train-{train_hash[:12]}",
            "train_sha256": train_hash,
            "test_sha256": test_hash,
            "cross_encoder_revision": MODEL_REVISION,
            "cross_encoder_device": device,
            "cross_encoder_batch_size": BATCH_SIZE,
            "trees": REFIT_PARAMS["iterations"],
            "ranker_params": REFIT_PARAMS,
            "features": FEATURES,
        }
        if any(key in previous and previous[key] != value for key, value in metadata.items()):
            parser.error("В папке уже есть файлы с другими настройками. Укажи --output-dir.")
        save_metrics(manifest, metadata)

        weights = dataset_dir / "cross_encoder"
        local_weights = (weights / "model.safetensors").is_file()
        if not local_weights:
            weights = output / "cross_encoder"
            local_weights = (weights / "model.safetensors").is_file()
        encoder = CrossEncoder(weights, device, BATCH_SIZE, local_files_only=local_weights)
        print(f"Готовлю признаки test, MiniLM на {device}.", flush=True)
        save_split(test_path, output / "test-features", encoder, validation=None)
        train_paths = cached_train_paths(dataset_dir, train_hash)
        if not (output / "ranker.cbm").exists() and not train_paths:
            train_paths = [output / "train-features", output / "validation-features"]
            save_split(train_path, train_paths[0], encoder, validation=False)
            save_split(train_path, train_paths[1], encoder, validation=True)
        del encoder
        if device == "mps":
            torch.mps.empty_cache()

        fitted = refit(train_paths, output)
        test = pd.read_parquet(output / "test-features")
        add_search_features(test)
        predictions = test[KEY].assign(score=fitted.predict(test[fitted.feature_names_]))
        write_submission(predictions, ROOT / "data/sample_submission.csv", output / "submission.csv")
        pack(output, test_path)


if __name__ == "__main__":
    main()
