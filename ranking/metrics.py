import numpy as np


def dcg_at_10(ranked):
    """Посчитать DCG@10 для каждой выдачи в заданном порядке."""
    top10 = ranked.groupby("search_id", sort=False).head(10)
    position = top10.groupby("search_id", sort=False).cumcount() + 1
    gain = top10["target"] / np.log2(position + 1)
    return gain.groupby(top10["search_id"], sort=False).sum()


def ndcg_at_10(candidates, scores):
    """Посчитать метрику задания. Скоры идут в порядке строк candidates."""
    ranked = candidates[["search_id", "item_id", "target"]].assign(
        score=np.asarray(scores)
    )
    ideal_dcg = dcg_at_10(ranked.sort_values("target", ascending=False))
    eligible = ideal_dcg[ideal_dcg > 0]
    if eligible.empty:
        raise ValueError("Для NDCG@10 нужна хотя бы одна выдача с target > 0")

    # При равных скорах первым идёт лексикографически меньший item_id.
    ranked = ranked.sort_values(["score", "item_id"], ascending=[False, True])
    actual_dcg = dcg_at_10(ranked).reindex(eligible.index)
    return float((actual_dcg / eligible).mean())
