import numpy as np
import polars as pl
from src.paths import ROOT, RAW
from src.ranking.models import load_model, predict
from .build import DATA
from .train import read, scale


def rank(folder, models):
    data = read(folder, [0]).sort('request_id', 'candidate_rank')
    sizes = data.group_by('request_id', maintain_order=True).len()['len'].to_numpy()
    group = np.repeat(np.arange(len(sizes)), sizes)
    names = [name for name in data.columns if name not in ('request_id', 'item_id', 'cutoff_us')]
    features = data.select(names).to_numpy().astype(np.float32)
    scores = []
    for i in range(3):
        model = load_model('LambdaRank', models / f'model_{i}.txt')
        if model.feature_name() != names:
            raise ValueError('Изменились признаки')
        values = predict(model, features)
        if not np.isfinite(values).all():
            raise ValueError('Некорректные оценки модели')
        scores.append(scale(values, group, sizes))
    return data.select('request_id', 'item_id', 'candidate_rank').with_columns(
        pl.Series('score', np.mean(scores, axis=0)))


def submit(folder, models, dest):
    requests = pl.read_parquet(RAW / 'requests.parquet', columns=['request_id'])
    ranked = rank(folder, models).sort(['request_id', 'score', 'candidate_rank', 'item_id'],
                                       descending=[False, True, False, False])
    top = ranked.group_by('request_id').agg(
        pl.col('item_id').head(10).cast(pl.String).str.join(' ').alias('item_ids'))
    answer = requests.join(top, on='request_id', how='left', maintain_order='left').fill_null('')
    temp = dest.with_suffix('.tmp')
    answer.write_csv(temp, quote_style='never')
    temp.replace(dest)


if __name__ == '__main__':
    submit(DATA, ROOT / 'models/refinement', ROOT / 'answer.csv')
