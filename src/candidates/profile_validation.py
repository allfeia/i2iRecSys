from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
import pyarrow.parquet as pq

from src.candidates.source_data import requests_for, batches, partition_events
from src.paths import CANDIDATES, EVALUATION, SPLITS
from .user_cf import profile
from .compare_profile import merge, KEYS


def generate(folder, output, step):
    queries = requests_for('val')
    cutoff = queries['cutoff_us'].unique().item()
    groups, _ = partition_events(queries, folder)
    base = pl.scan_parquet(CANDIDATES / 'val' / f'candidates_{cutoff}.parquet')
    parts = groups.select('request_id', (pl.col('group_id') % 32).alias('part'))
    base.select(*KEYS, 'rrf_rank').join(parts.lazy(), on='request_id').sink_parquet(
        pl.PartitionByKey(folder / 'base', by='part', include_key=False), mkdir=True)
    total = 0
    writer = None
    current = None
    pending = []
    try:
        for q, events in batches(groups, folder):
            part = q.item(0, 'group_id') % 32
            if current is not None and current != part:
                total += write_part(folder, current, pending, step, writer)
                pending = []
                print(total, flush=True)
            pending.append(profile(q, events))
            current = part
            if writer is None:
                schema = pending[0].select(*KEYS).with_columns(pl.lit(1, dtype=pl.UInt8).alias('rank')).to_arrow().schema
                writer = pq.ParquetWriter(output, schema, compression='zstd')
        total += write_part(folder, current, pending, step, writer)
    finally:
        if writer is not None:
            writer.close()
    if total != queries.height:
        raise ValueError('Не все запросы обработаны')


def write_part(folder, part, tables, step, writer):
    base = pl.read_parquet(folder / 'base' / f'part={part}' / '*.parquet', hive_partitioning=False)
    result = merge(base, pl.concat(tables), step)
    ranked = result.select(*KEYS, pl.col('item_id').cum_count().over('request_id').cast(pl.UInt8).alias('rank'))
    if ranked['rank'].max() > 100 or ranked.select(KEYS).is_duplicated().any():
        raise ValueError('Некорректный список кандидатов')
    writer.write_table(ranked.to_arrow(), row_group_size=125000)
    return ranked['request_id'].n_unique()


def run(output, step):
    output.parent.mkdir(exist_ok=True, parents=True)
    tmp = output.with_suffix('.tmp')
    with TemporaryDirectory() as folder:
        generate(Path(folder), tmp, step)
    tmp.replace(output)
    labels = pl.read_parquet(SPLITS / 'val/targets.parquet').select(KEYS)
    found = pl.scan_parquet(output).join(labels.lazy(), on=KEYS, how='semi').collect()
    stats = labels.group_by('request_id').len().join(
        found.group_by('request_id').len(name='hits'), on='request_id', how='left'
    ).fill_null(0)
    print('Recall@100', (stats['hits'] / stats['len']).mean(), 'Попадания', len(found))


if __name__ == '__main__':
    comparison = pl.read_csv(EVALUATION / 'profile.csv')
    step = comparison.filter(pl.col('split') == 'train').sort('recall', descending=True).item(0, 'step')
    run(CANDIDATES / 'profile/val.parquet', step)
