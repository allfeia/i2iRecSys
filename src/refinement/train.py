import numpy as np
import polars as pl
from src.ranking.models import predict
from src.ranking.data import Groups, targets
from src.preprocessing.split import DAY
from src.paths import ROOT
from .forest import fit_forest
from .build import DATA


def read(folder, days):
    return pl.read_parquet([folder / f'day{-d*DAY}.parquet' for d in days])


def learn(folder, days):
    frames = []
    for day in days:
        data = read(folder,[day])
        frames.append(data.filter(pl.col('target').max().over('request_id')>0))
    return Groups(pl.concat(frames).sort('request_id','candidate_rank'))


def scale(scores, group, sizes):
    means = np.bincount(group, weights=scores) / sizes
    centered = scores - means[group]
    std = np.sqrt(np.bincount(group, weights=centered ** 2) / sizes)
    return centered / np.maximum(std[group], 1e-6)


def validate(folder, output):
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in [2, 1]:
        train = learn(folder, range(4, d, -1))
        valid = Groups(read(folder, [d]))
        truth = targets('train', -d*DAY) if d == 2 else targets('val')
        scores = [scale(predict(m, valid.x), valid.group, valid.sizes) for m in fit_forest(train)]
        row = dict(day=29-d, **valid.evaluate(np.mean(scores, axis=0), truth))
        rows.append(row)
        print(row, flush=True)
        del train, valid
    pl.DataFrame(rows).write_csv(output / 'validation.csv')


def refit(folder, models):
    models.mkdir(parents=True, exist_ok=True)
    train = learn(folder, [4, 3, 2, 1])
    for i, model in enumerate(fit_forest(train)):
        model.save_model(str(models / f'model_{i}.txt'))
        print('Сохранена модель', i, flush=True)


if __name__ == '__main__':
    validate(DATA, ROOT / 'results/refinement')
    refit(DATA, ROOT / 'models/refinement')
