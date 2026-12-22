from pathlib import Path

import polars as pl

from src.candidates.source_data import GROUP, requests_for
from src.paths import CLEAN, SPLITS
from src.preprocessing.split import DAY, HOUR, time, update_catalog

VIEW = pl.col('event_type') == 'view'
FAVORITE = pl.col('event_type') == 'favorite'
MESSAGE = pl.col('event_type') == 'first_text_message'
META = ['item_id', *GROUP, 'location_id']
PARTS = 48


def catalog_at(history, cutoff):
    if cutoff == 0:
        return pl.read_parquet(CLEAN / 'catalog_final.parquet', columns=META)
    cards = None
    start = history.select(time.min()).collect().item()
    while start < cutoff:
        end = min(start + 3 * DAY, cutoff)
        cards = update_catalog(history, cards, start, end)
        start = end
    return cards.select(META)


def add_user_context(queries, history, cutoff):
    users = queries.select('user_id').unique()
    events = (
        history.select('user_id', 'microcat_id', 'event_type', time)
        .join(users.lazy(), on='user_id', how='semi')
        .collect(engine='streaming')
    )
    activity = events.group_by('user_id').agg(
        VIEW.sum().alias('user_views'),
        FAVORITE.sum().alias('user_favorites'),
        MESSAGE.sum().alias('user_messages'),
        (VIEW & (time >= cutoff - DAY)).sum().alias('user_views_24h'),
        (VIEW & (time >= cutoff - 7 * DAY)).sum().alias('user_views_7d')
    )
    interests = events.group_by('user_id', 'microcat_id').agg(
        VIEW.sum().alias('category_views'),
        MESSAGE.sum().alias('category_messages')
    )
    return (
        queries.join(activity, on='user_id', how='left')
        .join(interests, on=['user_id', 'microcat_id'], how='left')
        .with_columns(pl.col('category_views','category_messages').fill_null(0))
        .with_columns(
            (pl.col('category_views') / pl.col('user_views').clip(1)).cast(pl.Float32).alias('category_share'),
            ((cutoff - pl.col('anchor_view_offset_us')) / HOUR).cast(pl.Float32).alias('anchor_age_h')
        )
    )


def stage_inputs(split, cutoff, source, tmp, main_only=False):
    history = pl.scan_parquet(CLEAN / 'history_final.parquet').filter(time < cutoff)
    queries = requests_for(split, main_only=main_only).filter(pl.col('cutoff_us') == cutoff)
    queries = add_user_context(queries, history, cutoff)
    catalog = catalog_at(history, cutoff)
    if split == 'test':
        locations = catalog.select(pl.col('item_id').alias('anchor_item_id'),
                                   pl.col('location_id').alias('anchor_location_id'))
        queries = queries.join(locations, on='anchor_item_id', how='left')
    groups = queries.select(GROUP).unique().sort(GROUP).with_row_index('market')
    groups = groups.with_columns((pl.col('market') % PARTS).alias('part'))
    queries = queries.join(groups, on=GROUP)
    cards = catalog.join(groups, on=GROUP).select('item_id','location_id','market','part')
    del catalog
    print(cutoff, 'Подготовлены статистики пользователей и каталог', flush=True)
    codes = {'view': 0, 'favorite': 1, 'first_text_message': 2}
    events = history.select(
        'user_id', 'item_id', time.alias('ts'),
        pl.col('event_type').replace_strict(codes, return_dtype=pl.UInt8).alias('kind')
    ).join(cards.select('item_id','part').lazy(), on='item_id')
    pairs = pl.scan_parquet(source).join(queries.select('request_id','part').lazy(), on='request_id')
    for name, frame in [('events', events), ('pairs', pairs)]:
        frame.sink_parquet(pl.PartitionByKey(tmp / name, by='part', include_key=False),
                           compression='lz4', mkdir=True)
    return queries, cards


def parts(queries, cards, tmp):
    groups = queries.partition_by('part', as_dict=True)
    for (part,), requests in sorted(groups.items()):
        def read(name):
            return pl.read_parquet(Path(tmp) / name / f'part={part}' / '*.parquet', hive_partitioning=False)
        yield requests.drop('part'), cards.filter(pl.col('part') == part).drop('part'), read('events'), read('pairs')


def labels_for(split, queries):
    if split == 'test':
        return None
    return (
        pl.read_parquet(SPLITS / split / 'targets.parquet', columns=['request_id', 'item_id'])
        .join(queries.select('request_id'), on='request_id', how='semi')
        .with_columns(pl.lit(1, dtype=pl.UInt8).alias('target'))
    )
