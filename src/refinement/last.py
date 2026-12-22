import lightgbm as lgb
import numpy as np
import polars as pl

from src.paths import ROOT
from src.preprocessing.split import DAY
from src.ranking.data import Groups, targets
from .fast import MODELS as BASE, fit
from .intent import INTENT
from .train import read, scale
from .weighted import MODELS, train

EXTRA = ROOT / 'models/last'
REPORT = ROOT / 'results/last'
ORDER = ['request_id', 'candidate_rank', 'item_id']


def extra(days):
    parts = []
    target = pl.col('target')
    for day in days:
        frame = read(INTENT, [day]).filter(target.max().over('request_id') > 0)
        sample = np.random.default_rng(744 + day).random(frame.height)
        parts.append(frame.filter((target > 0) | pl.Series(sample < 0.24)))
        del frame

    groups = Groups(pl.concat(parts).sort(ORDER))
    del parts
    dataset = lgb.Dataset(groups.x, label=groups.y, group=groups.sizes, feature_name=groups.names)
    params = dict(
        objective='lambdarank', max_depth=7, num_leaves=45,
        learning_rate=0.07, feature_fraction=0.53, lambda_l2=7, min_data_in_leaf=90,
        seed=744, deterministic=True, force_col_wise=True, num_threads=5,
        verbosity=-1, lambdarank_truncation_level=12, max_bin=80
    )
    return lgb.train(params, dataset, num_boost_round=130)


def ensemble(days):
    yield BASE / '0.txt', fit(days, binary=False)
    yield BASE / '1.txt', fit(days, binary=True)
    yield MODELS / '0.txt', train(days, index=0)
    yield MODELS / '1.txt', train(days, index=1)
    yield EXTRA / 'model.txt', extra(days)


def model_paths():
    paths = [folder / f'{index}.txt' for folder in (BASE, MODELS) for index in (0, 1)]
    paths.append(EXTRA / 'model.txt')
    return paths


def validate():
    REPORT.mkdir(exist_ok=True, parents=True)
    rows = []
    for day in [2, 1]:
        valid = Groups(read(INTENT, [day]).sort(ORDER))
        truth = targets('train', -day * DAY) if day == 2 else targets('val')
        training_days = range(4, day, -1)
        scores = []
        for path, model in ensemble(training_days):
            raw = model.predict(valid.x, raw_score=True, num_threads=5)
            scores.append(scale(raw, valid.group, valid.sizes))
            print(29 - day, path.relative_to(ROOT), flush=True)

        prediction = np.mean(scores, axis=0)
        rows.append(dict(day=29 - day, version=8, **valid.evaluate(prediction, truth)))
        print(rows[-1], flush=True)
        del valid
    pl.DataFrame(rows).write_csv(REPORT / 'validation.csv')


if __name__ == '__main__':
    validate()
