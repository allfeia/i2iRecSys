import json
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from src.paths import ROOT, FEATURES, SPLITS
from src.ranking.models import load_model, predict
from src.evaluation.metrics import load_validation, ndcg_at_k, hit_rate_at_k, recall_at_k


def score_all(folder):
    models = ROOT / 'models/ranking'
    cfg = json.loads((models / 'best.json').read_text())
    model = load_model(cfg['algorithm'], models / cfg['file'])
    with pq.ParquetFile(FEATURES / 'val/val.parquet') as data:
        for i, batch in enumerate(data.iter_batches(batch_size=500_000)):
            frame = pl.from_arrow(batch)
            x = frame.select(cfg['features']).to_numpy().astype(np.float32)
            scores = predict(model, x)
            if not np.isfinite(scores).all():
                raise ValueError('Некорректная оценка модели')
            top = (frame.select('request_id', 'item_id', 'candidate_rank')
                   .with_columns(pl.Series('score', scores))
                   .sort(['score', 'candidate_rank'], descending=[True, False])
                   .group_by('request_id').head(10))
            top.write_parquet(folder / f'{i}.parquet')
    return (pl.read_parquet(folder / '*.parquet')
            .sort(['score', 'candidate_rank'], descending=[True, False])
            .group_by('request_id').agg(pl.col('item_id').head(10)))


def evaluate_all(dest):
    queries, targets = load_validation(SPLITS / 'val')
    with TemporaryDirectory() as tmp:
        lists = score_all(Path(tmp))
    if not set(lists['request_id']).issubset(queries):
        raise ValueError('Неизвестный request_id')
    top = {q: items for q, items in lists.iter_rows() if q in targets}
    pairs = (pl.scan_parquet(FEATURES / 'val/val.parquet')
             .filter(pl.col('target') == 1).select('request_id', 'item_id')
             .collect().group_by('request_id').agg('item_id'))
    hits = dict(pairs.iter_rows())
    values = np.array([(recall_at_k(hits.get(q, []), y), ndcg_at_k(top.get(q, []), y),
                        hit_rate_at_k(top.get(q, []), y)) for q, y in targets.items()])
    rows = []
    for group, n in [('with_targets', len(targets)), ('all', len(queries))]:
        scores = dict(zip(['Recall@100','NDCG@10','HitRate@10'], values.sum(axis=0) / n))
        rows.append(dict(group=group, requests=n, **scores))
    coverage = dict(requests=len(queries), nonempty=len(lists),
                    full_lists=lists['item_id'].list.len().eq(10).sum(),
                    queries_with_hits=len(hits), positive_pairs=len(pairs.explode('item_id')))
    print(coverage, rows)
    pl.DataFrame([coverage]).write_csv(dest.with_name('coverage.csv'))
    pl.DataFrame(rows).write_csv(dest)


if __name__ == '__main__':
    evaluate_all(ROOT / 'results/ranking/full_validation.csv')
