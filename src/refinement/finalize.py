import lightgbm as lgb
import numpy as np
import polars as pl

from src.features.build import feature_columns
from src.paths import RAW
from .check_answer import check
from .train import read, scale


def score_candidates(frame, paths):
    sizes = frame.group_by('request_id', maintain_order=True).len()['len'].to_numpy()
    group = np.repeat(np.arange(len(sizes)), sizes)
    names = feature_columns(frame)
    features = frame.select(pl.col(names).cast(pl.Float32)).to_numpy()
    scores = []
    for path in paths:
        model = lgb.Booster(model_file=str(path))
        if model.feature_name() != names:
            raise ValueError(f'Признаки не совпадают с моделью {path}')
        raw = model.predict(features, raw_score=True, num_threads=5)
        scores.append(scale(raw, group, sizes))
    return np.mean(scores, axis=0)


def rank(frame, paths):
    frame = frame.sort('request_id', 'candidate_rank')
    scores = score_candidates(frame, paths)
    pairs = frame.select('request_id', 'item_id', 'candidate_rank')
    del frame

    top = (pairs.with_columns(pl.Series('score', scores))
           .sort(['request_id', 'score', 'candidate_rank'], descending=[False, True, False])
           .group_by('request_id').head(10))
    answer = top.group_by('request_id').agg(
        pl.col('item_id').cast(pl.String).str.join(' ').alias('item_ids')
    )
    return answer


def forecast(folder, path, paths):
    frame = read(folder, [0])
    answer = rank(frame, paths)
    requests = pl.read_parquet(RAW / 'requests.parquet', columns=['request_id'])
    ordered = requests.join(answer, on='request_id', how='left', maintain_order='left')
    ordered.write_csv(path, quote_style='never')
    check(path)
