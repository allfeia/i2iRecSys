import json

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from src.paths import ROOT, RAW
from src.ranking.models import load_model, predict
from .prepare import DATA
from .refit import FINAL

KEYS = ['request_id', 'item_id', 'candidate_rank']


def score():
    config = json.loads((FINAL / 'ranker.json').read_text())
    model = load_model(config['algorithm'], FINAL / config['file'])
    batches = []
    with pq.ParquetFile(DATA / 'features.parquet') as data:
        for batch in data.iter_batches(batch_size=250_000):
            frame = pl.from_arrow(batch)
            x = frame.select(config['features']).to_numpy().astype(np.float32)
            scores = predict(model, x)
            if not np.isfinite(scores).all():
                raise ValueError('Некорректные оценки модели')
            batches.append(frame.select(KEYS).with_columns(pl.Series('score', scores)))
    return pl.concat(batches)


def submit():
    requests = pl.read_parquet(RAW / 'requests.parquet', columns=['request_id'])
    ranked = score().sort(['request_id', 'score', 'candidate_rank', 'item_id'],
                          descending=[False, True, False, False])
    top = ranked.group_by('request_id').agg(
        pl.col('item_id').head(10).cast(pl.String).str.join(' ').alias('item_ids')
    )
    answer = requests.join(top, on='request_id', how='left', maintain_order='left').fill_null('')
    temp = ROOT / 'answer.tmp.csv'
    answer.write_csv(temp, quote_style='never')
    temp.replace(ROOT / 'answer.csv')
    print('Запросов:', len(answer), 'Кандидатов:', len(ranked))


if __name__ == '__main__':
    submit()
