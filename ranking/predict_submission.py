import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from ranking.experiment_ranker_text import ALL_FEATURES, CATEGORICAL, ROOT, read_feature_chunks


KEY = ["search_id", "item_id"]


def write_submission(predictions, template_path, path):
    template = pd.read_csv(template_path, usecols=KEY, dtype="str")
    submission = template.merge(predictions, on=KEY, how="left", sort=False, validate="one_to_one")
    if len(predictions) != len(template) or not np.isfinite(submission["score"]).all():
        raise ValueError("Для каждой пары из sample_submission нужен один конечный скор.")
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", newline="") as stream:
        submission.to_csv(stream, index=False)
        stream.flush()
        path.hardlink_to(stream.name)
    print(f"{path}: {len(submission):,} строк.", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Обучить текстовый ранкер и собрать submission.csv.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "submission-ranker-text")
    parser.add_argument("--model", type=Path, help="Сохранённый ранкер для повторного расчёта скоров.")
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if (output / "submission.csv").exists() or (not args.model and (output / "ranker.cbm").exists()):
        parser.error("В выходной папке уже есть результаты. Укажи другую папку через --output-dir.")

    data = ROOT / "data"
    model = CatBoostRanker()
    if args.model:
        model.load_model(str(args.model))
    else:
        print("Считываю весь train и рассчитываю текстовые признаки.", flush=True)
        train = pd.concat(
            (chunk.drop(columns="item_id") for chunk in read_feature_chunks(
                data / "train.csv.gz", extra_columns=("target",)
            )),
            ignore_index=True,
        ).sort_values("search_id", kind="stable")
        print(f"Обучаю ранкер на {len(train):,} показах.", flush=True)
        pool = Pool(train[ALL_FEATURES], label=train["target"],
                    group_id=train["search_id"], cat_features=CATEGORICAL)
        del train
        model.fit(pool, verbose=100)
        del pool
        model.save_model(str(output / "ranker.cbm"))
        print(f"Модель сохранена: {output / 'ranker.cbm'}", flush=True)

    print("Считаю прогнозы для test.", flush=True)
    predictions = pd.concat(
        (chunk[KEY].assign(score=model.predict(chunk[ALL_FEATURES]))
         for chunk in read_feature_chunks(data / "test.csv.gz")),
        ignore_index=True,
    )
    write_submission(predictions, data / "sample_submission.csv", output / "submission.csv")


if __name__ == "__main__":
    main()
