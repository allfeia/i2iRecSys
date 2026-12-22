import polars as pl
from src.paths import CLEAN, SPLITS

HOUR = 60 * 60 * 1_000_000
DAY = 24 * HOUR

train_dates = [-4 * DAY, -3 * DAY, -2 * DAY]
val_date = -DAY
time = pl.col('event_time_offset_us')
keys = ['user_id', 'microcat_id', 'region_id']


def update_catalog(history, cards, start, end):
    events = (
        history.filter((time >= start) & (time < end))
        .select('item_id', 'microcat_id', 'region_id', 'location_id', 'event_time_offset_us')
        .collect(engine='streaming')
    )
    # При одинаковом времени фиксируем порядок по метаданным.
    events = events.sort(['event_time_offset_us', 'microcat_id', 'region_id', 'location_id'])
    latest = events.unique('item_id', keep='last')
    if cards is None:
        return latest
    return pl.concat([cards, latest]).unique('item_id', keep='last')


def make_requests(history, cutoff, catalog):
    views = (
        history.filter((pl.col('event_type') == 'view') &
                       (time >= cutoff - 6 * HOUR) & (time < cutoff))
        .select('user_id', 'item_id', 'event_time_offset_us')
        .collect(engine='streaming')
    )
    views = views.join(catalog, on='item_id')
    latest = views.filter(time == time.max().over(keys))

    return latest.sort('item_id').unique(keys, keep='first').select(
        pl.format(f'{cutoff}_{{}}_{{}}', 'user_id', 'item_id').alias('request_id'),
        *keys,
        pl.col('item_id').alias('anchor_item_id'),
        pl.col('location_id').alias('anchor_location_id'),
        time.alias('anchor_view_offset_us'),
        pl.lit(cutoff).alias('cutoff_us')
    )


def first_messages(history):
    return (
        history.filter(pl.col('event_type') == 'first_text_message')
        .group_by('user_id', 'item_id')
        .agg(time.min().alias('message_us'))
        .collect(engine='streaming')
    )


def make_targets(messages, requests, cutoff, catalog):
    msg = pl.col('message_us')
    future = messages.filter((msg >= cutoff) & (msg < cutoff + DAY))
    future = future.join(catalog, on='item_id')

    return (
        requests.join(future, on=keys)
        .filter(pl.col('item_id') != pl.col('anchor_item_id'))
        .select('request_id', 'item_id', 'message_us')
    )


def check_dates(requests, targets):
    cutoff = pl.col('cutoff_us')
    view = pl.col('anchor_view_offset_us')
    msg = pl.col('message_us')
    pairs = targets.join(requests, on='request_id')

    if requests.filter((view < cutoff - 6 * HOUR) | (view >= cutoff)).height:
        raise ValueError('Просмотр вне окна запроса')
    if pairs.height != targets.height or pairs.filter((msg < cutoff) | (msg >= cutoff + DAY)).height:
        raise ValueError('Проверьте запросы и время сообщений')


def save_split(name, requests, targets):
    check_dates(requests, targets)
    folder = SPLITS / name
    folder.mkdir(parents=True, exist_ok=True)
    requests.sort('request_id').write_parquet(folder / 'requests.parquet')
    targets.sort('request_id', 'item_id').write_parquet(folder / 'targets.parquet')
    print(name, 'запросов:', requests.height, 'таргетов:', targets.height)


def build_splits():
    history = pl.scan_parquet(CLEAN / 'history_final.parquet')
    messages = first_messages(history)
    if max(train_dates) + DAY > val_date:
        raise ValueError('Целевые периоды пересекаются')

    # Обновляем каталог только по уже доступным событиям.
    cards = None
    start = -28 * DAY
    queries, targets = [], []

    for cutoff in train_dates + [val_date]:
        while start < cutoff:
            end = min(start + 3 * DAY, cutoff)
            cards = update_catalog(history, cards, start, end)
            start = end

        catalog = cards.filter(pl.col('region_id') != -1).drop('event_time_offset_us')
        q = make_requests(history, cutoff, catalog)
        y = make_targets(messages, q, cutoff, catalog)
        queries.append(q)
        targets.append(y)
        print('День', 29 + cutoff // DAY, 'запросов:', q.height, 'таргетов:', y.height)
    save_split('train', pl.concat(queries[:-1]), pl.concat(targets[:-1]))
    save_split('val', queries[-1], targets[-1])


if __name__ == '__main__':
    build_splits()
