from collections import defaultdict
from functools import cache

import numpy as np


def _top(items, k):
    if k < 1:
        raise ValueError("k должно быть положительным")
    top = items[:k]
    if len(set(top)) != len(top):
        raise ValueError("В выдаче повторяется item_id")
    return top


def recall_at_k(candidates, targets, k=100):
    relevant = set(targets)
    top = _top(candidates, k)
    return len(relevant.intersection(top)) / len(relevant) if relevant else 0.0


@cache
def _discounts(k):
    # Индекс 0 соответствует первой позиции с весом 1 / log2(2).
    weights = 1 / np.log2(np.arange(2, k + 2))
    return weights, weights.cumsum()


def ndcg_at_k(ranked, targets, k=10):
    relevant = set(targets)
    top = _top(ranked, k)
    if not relevant:
        return 0.0
    weights, ideal = _discounts(k)
    hits = np.fromiter((item in relevant for item in top), dtype=bool, count=len(top))
    dcg = weights[:len(top)][hits].sum()
    idcg = ideal[min(k, len(relevant)) - 1]
    return float(dcg / idcg)


def hit_rate_at_k(ranked, targets, k=10):
    return float(not set(targets).isdisjoint(_top(ranked, k)))


def coverage_at_k(request_ids, ranked, catalog_ids, k=10):
    if k < 1:
        raise ValueError("k должно быть положительным")
    shown = set()
    total = nonempty = full = slots = 0
    for q in request_ids:
        top = _top(ranked.get(q, ()), k)
        shown.update(top)
        total += 1
        nonempty += len(top) > 0
        full += len(top) == k
        slots += len(top)

    if isinstance(catalog_ids, (set, frozenset)):
        catalog_ids = list(catalog_ids)
    catalog = np.unique(catalog_ids)
    if not total or not len(catalog):
        raise ValueError("Для расчета покрытия нужны запросы и непустой каталог")
    if shown and not np.isin(list(shown), catalog, assume_unique=True).all():
        raise ValueError("В выдаче есть объявления вне каталога")
    return {
        "request_coverage": nonempty / total,
        "full_list_share": full / total,
        "slot_coverage": slots / (total * k),
        "catalog_coverage": len(shown) / len(catalog),
    }


def load_validation(folder):
    from pathlib import Path
    import polars as pl

    folder = Path(folder)
    requests = pl.read_parquet(folder / "requests.parquet", columns=["request_id"])
    pairs = pl.read_parquet(folder / "targets.parquet", columns=["request_id", "item_id"])
    targets = defaultdict(set)
    for q, item in pairs.iter_rows():
        targets[q].add(item)
    return requests["request_id"].to_list(), dict(targets)


def evaluate(request_ids, targets, candidates, ranked, catalog_ids):
    ids = list(request_ids)
    known = set(ids)
    if len(ids) != len(known):
        raise ValueError("Повтор request_id")
    for mapping in (targets, candidates, ranked):
        if not known.issuperset(mapping):
            raise ValueError("Неизвестный request_id")

    coverage = coverage_at_k(ids, ranked, catalog_ids)
    scores = []
    for q, items in targets.items():
        relevant = set(items)
        if not relevant:
            continue
        top = ranked.get(q, ())
        scores.append((
            recall_at_k(candidates.get(q, ()), relevant),
            ndcg_at_k(top, relevant),
            hit_rate_at_k(top, relevant),
        ))

    names = ("Recall@100", "NDCG@10", "HitRate@10")
    sums = np.sum(scores, axis=0) if scores else np.zeros(3)
    return {
        "requests": len(ids),
        "with_targets": len(scores),
        "all_requests": dict(zip(names, (sums / len(ids)).tolist())),
        "positive_requests": dict(zip(names, (sums / len(scores)).tolist())) if scores else None,
        "coverage": coverage,
    }
