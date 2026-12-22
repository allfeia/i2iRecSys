from pathlib import Path

import polars as pl

from src.evaluation.baseline import historical_catalog
from src.paths import CLEAN, SPLITS, RAW
from src.preprocessing.split import time

GROUP = ['microcat_id', 'region_id']


def requests_for(split, main_only=False):
    if split == 'test':
        cards = pl.scan_parquet(CLEAN / 'catalog_final.parquet').select('item_id', *GROUP)
        path = RAW / 'requests.parquet' if main_only else SPLITS / 'test/requests_extra.parquet'
        queries = pl.scan_parquet(path)
        return queries.join(cards, left_on='anchor_item_id', right_on='item_id', how='left').with_columns(
            pl.lit(0, dtype=pl.Int64).alias('cutoff_us')
        ).collect(engine='streaming')
    return pl.read_parquet(SPLITS / split / 'requests.parquet')


def partition_events(queries, path):
    cutoff = queries['cutoff_us'].unique().item()
    events = pl.scan_parquet(CLEAN / 'history_final.parquet').filter(time < cutoff)
    if cutoff == 0:
        catalog = pl.read_parquet(CLEAN / 'catalog_final.parquet', columns=['item_id', *GROUP])
    else:
        catalog = historical_catalog(events, cutoff)

    groups = queries.select(GROUP).unique().sort(GROUP).with_row_index('group_id')
    if groups.null_count().sum_horizontal().item() or (groups['region_id'] == -1).any():
        raise ValueError('Неизвестный регион или категория опорного объявления')
    cards = catalog.join(groups, on=GROUP).select('item_id', 'group_id')
    queries = queries.join(groups, on=GROUP).sort('group_id', 'request_id')
    if queries.join(cards, left_on=['anchor_item_id','group_id'],
                    right_on=['item_id','group_id'], how='anti').height:
        raise ValueError('Опорное объявление отсутствует в группе')
    kinds = {'view': 0, 'favorite': 1, 'first_text_message': 2}
    history = events.select(
        'user_id', 'item_id', time.alias('ts'),
        pl.col('event_type').replace_strict(kinds, return_dtype=pl.UInt8).alias('kind')
    ).join(cards.lazy(), on='item_id').with_columns((pl.col('group_id') % 32).alias('part'))
    history.sink_parquet(pl.PartitionByKey(path, by='part', include_key=False), compression='lz4', mkdir=True)
    return queries, catalog.filter(pl.col('region_id') != -1).height


def batches(queries, folder):
    groups = queries.partition_by('group_id', as_dict=True)
    for path in sorted(Path(folder).glob('part=*')):
        rows = pl.read_parquet(path / '*.parquet', hive_partitioning=False)
        rows = rows.sort('group_id','user_id','ts','item_id','kind')
        for events in rows.partition_by('group_id'):
            gid = events.item(0, 'group_id')
            yield groups.pop((gid,)), events
    if groups:
        raise ValueError('Не обработаны все группы запросов')
