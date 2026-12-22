from itertools import islice
from time import perf_counter

import polars as pl

from src.evaluation.metrics import evaluate, load_validation
from src.paths import CLEAN, EVALUATION, SPLITS
from src.preprocessing.split import DAY, keys, time, update_catalog

GROUP = ['microcat_id', 'region_id']
PAIR = ['user_id', 'item_id']
HALF_LIFE = 3 * DAY


def historical_catalog(history, cutoff):
    cards = None
    start = history.select(time.min()).collect().item()
    while start < cutoff:
        end = min(start + 3 * DAY, cutoff)
        cards = update_catalog(history, cards, start, end)
        start = end
    return cards.filter(pl.col('region_id') != -1).select('item_id', *GROUP)


def previous_contacts(history, requests):
    contacts = history.filter(pl.col('event_type') == 'first_text_message').select(PAIR)
    users = requests.select('user_id').unique()
    return contacts.collect(engine='streaming').join(users, on='user_id', how='semi').unique()


def popularity_scores(history, catalog, cutoff):
    weight = 2.0 ** ((time - cutoff) / HALF_LIFE)
    scores = (
        history.filter(pl.col('event_type') == 'view')
        .group_by('item_id')
        .agg(
            pl.len().alias('views'),
            (weight * 1_000_000_000).round().cast(pl.Int64).sum().alias('decayed')
        )
        .collect(engine='streaming')
    )
    return catalog.join(scores, on='item_id', how='inner')


def popular_recommendations(scores, requests, contacts, score):
    blocked = {
        user: set(items)
        for user, items in contacts.group_by('user_id').agg('item_id').iter_rows()
    }
    limit = 101 + max(map(len, blocked.values()), default=0)
    groups = (
        scores.sort([score, 'item_id'], descending=[True, False])
        .group_by(GROUP).agg(pl.col('item_id').head(limit))
    )
    pools = {(cat, region): items for cat, region, items in groups.iter_rows()}
    columns = ['request_id', 'user_id', 'anchor_item_id', *GROUP]
    result = {}
    for q, user, anchor, cat, region in requests.select(columns).iter_rows():
        pool = pools.get((cat, region), ())
        exclude = blocked.get(user, ())
        valid = (item for item in pool if item != anchor and item not in exclude)
        result[q] = list(islice(valid, 100))
    return result


def personal_recommendations(history, catalog, requests, contacts, event):
    users = requests.select('user_id').unique()
    recent = (
        history.filter(pl.col('event_type') == event)
        .select(*PAIR, time)
        .join(users.lazy(), on='user_id', how='semi')
        .group_by(PAIR).agg(time.max().alias('last_event'))
        .collect(engine='streaming')
    )
    eligible = recent.join(contacts, on=PAIR, how='anti').join(catalog, on='item_id')
    ranked = (
        eligible.join(requests.select(*keys, 'request_id', 'anchor_item_id'), on=keys)
        .filter(pl.col('item_id') != pl.col('anchor_item_id'))
        .sort(['last_event', 'item_id'], descending=[True, False])
        .group_by('request_id').agg(pl.col('item_id').head(100))
    )
    return dict(ranked.iter_rows())


def run_baselines():
    folder = SPLITS / 'val'
    requests = pl.read_parquet(folder / 'requests.parquet')
    cutoff = requests['cutoff_us'].unique().item()
    history = pl.scan_parquet(CLEAN / 'history_final.parquet').filter(time < cutoff)
    print('Восстанавливаем каталог и предыдущие контакты', flush=True)
    catalog = historical_catalog(history, cutoff)
    contacts = previous_contacts(history, requests)
    ids, targets = load_validation(folder)
    catalog_ids = catalog['item_id'].to_numpy()
    rows = []

    def measure(name, predictions):
        report = evaluate(ids, targets, predictions, predictions, catalog_ids)
        row = {'model': name, 'requests': report['requests'], 'with_targets': report['with_targets'],
               **report['positive_requests'], **report['coverage'],
               **{key + '_all': val for key, val in report['all_requests'].items()}}
        rows.append(row)
        print(name, report['positive_requests'], flush=True)

    scores = popularity_scores(history, catalog, cutoff)
    for name, score in [('Popularity', 'views'), ('Time-decayed Popularity', 'decayed')]:
        measure(name, popular_recommendations(scores, requests, contacts, score))
    del scores

    for name, event in [('Personal History', 'view'), ('Favorites', 'favorite')]:
        measure(name, personal_recommendations(history, catalog, requests, contacts, event))

    output = EVALUATION
    output.mkdir(parents=True, exist_ok=True)
    result = pl.DataFrame(rows)
    result.write_csv(output / 'baseline.csv')
    return result


if __name__ == '__main__':
    start = perf_counter()
    run_baselines()
    print('Время выполнения, с:', round(perf_counter() - start, 1))
