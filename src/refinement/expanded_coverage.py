import polars as pl

from src.paths import ROOT, SPLITS
from src.preprocessing.split import DAY
from .expand import DEST
from .neighbors import DATA as NEIGHBORS


def report(d, folder=DEST, limit=100):
    cutoff = -d * DAY
    split = SPLITS / ('val' if d == 1 else 'train')
    queries = pl.read_parquet(split / 'requests.parquet', columns=['request_id', 'cutoff_us'])
    queries = queries.filter(pl.col('cutoff_us') == cutoff)
    targets = pl.read_parquet(split / 'targets.parquet', columns=['request_id', 'item_id'])
    targets = targets.join(queries, on='request_id', how='semi').unique()

    pairs = pl.read_parquet(
        folder / f'day{cutoff}.parquet', columns=['request_id', 'item_id', 'candidate_rank']
    )
    matched = targets.join(pairs, on=['request_id', 'item_id'], how='left', validate='1:1')
    rank = pl.col('candidate_rank')
    totals = matched.group_by('request_id').agg(
        pl.len().alias('total'),
        rank.count().alias('hits'),
        (rank <= limit).sum().alias('base'),
        (rank > limit).sum().alias('plus'),
    )
    return totals.select(
        pl.lit(29 - d).alias('day'),
        (pl.col('hits') / pl.col('total')).mean().alias('recall_expanded'),
        (pl.col('base') / pl.col('total')).mean().alias('recall_base'),
        pl.col('plus').sum().alias('added_targets'),
        ((pl.col('base') == 0) & (pl.col('plus') > 0)).sum().alias('new_hits'),
    )


if __name__ == '__main__':
    for source, limit in [(DEST, 100), (NEIGHBORS, 140)]:
        folder = ROOT / 'results' / source.name
        folder.mkdir(exist_ok=True, parents=True)
        rows = [report(day, source, limit) for day in (2, 1)]
        pl.concat(rows).write_csv(folder / 'coverage.csv')
