from tempfile import TemporaryDirectory

import polars as pl
from threadpoolctl import threadpool_limits

from src.candidates.compare_profile import merge
from src.candidates.generate import candidate_frame, rrf_weights
from src.candidates.retrieval import retrieve
from src.candidates.source_data import batches, partition_events
from src.candidates.user_cf import profile
from src.paths import RRF
from src.tuning.calibrate import calibration_day


def calibrate():
    requests, truth, end = calibration_day()
    sample = requests.join(truth, on='request_id', how='semi')
    weights = rrf_weights('optuna', end)
    base, extra = [], []
    with TemporaryDirectory() as folder, threadpool_limits(1, user_api='blas'):
        grouped, _ = partition_events(sample, folder)
        for q, events in batches(grouped, folder):
            ids, _, merged = retrieve(q, events, weights)
            base.append(candidate_frame(q, ids, merged).select('request_id', 'item_id', 'rrf_rank'))
            extra.append(profile(q, events))
    base, extra = pl.concat(base), pl.concat(extra)
    truth = truth.with_columns((1 / pl.len().over('request_id')).alias('weight'))
    scores = []
    for step in [0., 0.5, 1., 1.5, 2., 3., 5., 8., 12.]:
        pool = merge(base, extra, step)
        found = truth.join(pool, on=['request_id', 'item_id'], how='semi')
        scores.append(dict(step=step, recall=found['weight'].sum()/len(sample), trained_until_us=end))
    result = pl.DataFrame(scores).sort('recall', descending=True)
    result.write_csv(RRF / 'profile_train.csv')
    print(result)


if __name__ == '__main__':
    calibrate()
