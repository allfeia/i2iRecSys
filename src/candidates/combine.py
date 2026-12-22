import polars as pl

from src.paths import RRF, EVALUATION
from src.preprocessing.split import val_date
from .compare_profile import merge, KEYS
from .user_cf import profile


def step_for(cutoff):
    if cutoff < val_date:
        table = pl.read_csv(RRF / 'profile_train.csv')
        if table['trained_until_us'].max() > cutoff:
            raise ValueError('Шаг подобран на данных из будущего')
    else:
        table = pl.read_csv(EVALUATION / 'profile.csv').filter(pl.col('split') == 'train')
    return table.sort('recall', descending=True).item(0, 'step')


def combine(q, cards, events, base, step):
    groups = q.partition_by('market', as_dict=True)
    data = events.join(cards.select('item_id', 'market'), on='item_id')
    data = data.sort('market', 'user_id', 'ts', 'item_id', 'kind')
    tables = []
    for group in data.partition_by('market'):
        market = group.item(0, 'market')
        tables.append(profile(groups.pop((market,)), group))
    if groups:
        raise ValueError('Нет истории для части групп')
    extra = pl.concat(tables)
    if step:
        pool = merge(base, extra, step).drop('priority')
    else:
        pool = base.join(extra, on=KEYS, how='left').sort('request_id', 'rrf_rank')
    pool = pool.fill_null(0).with_columns(
        (pl.col('source_count') + (pl.col('profile_rank') > 0).cast(pl.UInt8)).alias('source_count'),
        pl.col('item_id').cum_count().over('request_id').cast(pl.UInt8).alias('candidate_rank')
    )
    if pool['candidate_rank'].max() > 100 or pool.select(KEYS).is_duplicated().any():
        raise ValueError('Повторы или превышен лимит кандидатов')
    return pool
