from tempfile import TemporaryDirectory
from pathlib import Path

import polars as pl

from src.paths import CLEAN, RRF
from src.candidates.retrieval import SOURCES
from src.preprocessing.split import DAY, check_dates, first_messages, make_requests, make_targets, time, train_dates, update_catalog
from src.tuning.tune_rrf import Pool, optimize
from src.tuning.rrf_pools import collect_pool


def calibration_day():
    cutoff = min(train_dates) - DAY
    history = pl.scan_parquet(CLEAN / 'history_final.parquet').filter(time < cutoff + DAY)
    cards = None
    for start in range(-28 * DAY, cutoff, 3 * DAY):
        cards = update_catalog(history, cards, start, min(start + 3 * DAY, cutoff))
    catalog = cards.filter(pl.col('region_id') != -1).drop('event_time_offset_us')
    requests = make_requests(history, cutoff, catalog)
    targets = make_targets(first_messages(history), requests, cutoff, catalog)
    check_dates(requests, targets)
    return requests, targets, cutoff + DAY


def fit_train_weights(out):
    requests, targets, end = calibration_day()
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        requests.write_parquet(folder / 'requests.parquet')
        targets.write_parquet(folder / 'targets.parquet')
        collect_pool(folder, folder / 'sources.npz')
        pool = Pool(folder / 'sources.npz', folder)
        weights = optimize(pool)
    out.mkdir(exist_ok=True, parents=True)
    pl.DataFrame({'source': SOURCES, 'optuna': weights, 'trained_until_us': end}).write_csv(
        out / 'rrf_train_weights.csv'
    )
    print('Запросов с целями:', pool.n, 'Recall на калибровке:', pool.recall(pool.ranks(weights)))


if __name__ == '__main__':
    fit_train_weights(RRF)
