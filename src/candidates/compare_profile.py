from tempfile import TemporaryDirectory
from pathlib import Path

import polars as pl
import numpy as np

from src.paths import CANDIDATES, EVALUATION, SPLITS
from src.candidates.source_data import requests_for
from src.evaluation.metrics import recall_at_k
from .user_cf import collect

KEYS = ['request_id', 'item_id']


def merge(base, profile, step):
    if not step:
        return base.sort('request_id', 'rrf_rank')
    return (base.join(profile, on=KEYS, how='full', coalesce=True)
            .with_columns(pl.min_horizontal(
                pl.col('rrf_rank'), 10 + step * pl.col('profile_rank').cast(pl.Float32)
            ).alias('priority'))
            .sort('request_id', 'priority', 'rrf_rank', 'item_id', nulls_last=True)
            .group_by('request_id', maintain_order=True).head(100))


def evaluate(split, path, steps):
    requests = requests_for(split)
    cutoff = requests['cutoff_us'].max()
    day = requests.filter(pl.col('cutoff_us') == cutoff)
    truth = (pl.read_parquet(SPLITS / split / 'targets.parquet')
             .join(day, on='request_id', how='semi').group_by('request_id').agg('item_id'))
    targets = dict(truth.iter_rows())
    base = (pl.scan_parquet(CANDIDATES / split / f'candidates_{cutoff}.parquet')
            .select(*KEYS, 'rrf_rank').join(truth.lazy().select('request_id'), on='request_id', how='semi')
            .collect(engine='streaming'))
    profile = pl.read_parquet(path)
    rows = []
    for step in steps:
        result = merge(base, profile, step)
        lists = dict(result.group_by('request_id').agg('item_id').iter_rows())
        hits = [recall_at_k(lists.get(q, []), y) for q, y in targets.items()]
        rows.append(dict(split=split, step=float(step), recall=float(np.mean(hits)),
                         with_hits=int(np.count_nonzero(hits)), queries=len(targets)))
    print(rows, flush=True)
    return rows


def compare(folder, dest):
    train = evaluate('train', folder / 'train.parquet', [0, 0.5, 1, 1.5, 2, 3, 5, 8, 12])
    best = max(train, key=lambda row: row['recall'])
    val = evaluate('val', folder / 'val.parquet', [0, best['step']])
    pl.DataFrame(train + val).write_csv(dest)


if __name__ == '__main__':
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for split in ['train', 'val']:
            collect(split, folder / f'{split}.parquet')
        compare(folder, EVALUATION / 'profile.csv')
