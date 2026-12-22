from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import optuna
import polars as pl

from src.evaluation.metrics import load_validation
from src.paths import RRF, SPLITS
from src.candidates.retrieval import SOURCES, K
from src.tuning.rrf_pools import collect_pool

TRIALS = 100
SEED = 42


class Pool:
    def __init__(self, path, split):
        _, targets = load_validation(SPLITS / split)
        with np.load(path) as arrays:
            names = arrays['ids']
            lists = arrays['pool']
            self.total = int(arrays['total'])
            self.cutoff = int(arrays['cutoff'])
        self.n = len(names)
        self.counts = np.array([len(targets[q]) for q in names])
        self.ideal = np.cumsum(1 / np.log2(np.arange(2, 12)))[self.counts.clip(max=10) - 1]
        self.indices = []
        self.lengths = []
        self.hits = []
        for i, sources in enumerate(lists):
            ids, inverse = np.unique(sources.ravel(), return_inverse=True)
            valid = ids < 2**31
            matched = np.isin(ids[valid], list(targets[names[i]]))
            if not matched.any():
                continue
            positions = np.zeros((len(ids), len(SOURCES)), dtype=np.uint8)
            s, pos = np.nonzero(sources < 2**31)
            positions[inverse.reshape(sources.shape)[s, pos], s] = pos + 1
            self.indices.append(positions[valid])
            self.lengths.append(matched.size)
            self.hits.extend((i, len(self.lengths)-1, j) for j in np.flatnonzero(matched))
        self.indices = np.concatenate(self.indices).T.copy()
        starts = np.cumsum([0, *self.lengths])
        self.hit_queries, groups, offsets = np.array(self.hits).T
        self.windows = [(starts[g], starts[g+1], starts[g]+j) for g,j in zip(groups, offsets)]

    def ranks(self, weights):
        scores = np.zeros(self.indices.shape[1])
        for weight, ranks in zip(weights, self.indices):
            lookup = np.r_[0., weight / np.arange(21, 21+K)]
            scores += lookup[ranks]
        return np.array([1 + np.count_nonzero(scores[a:j] >= scores[j])
                         + np.count_nonzero(scores[j+1:b] > scores[j])
                         for a,b,j in self.windows])

    def recall(self, ranks):
        return float(np.sum(1 / self.counts[self.hit_queries[ranks <= K]]) / self.n)

    def report(self, weights):
        ranks = self.ranks(weights)
        top = ranks <= 10
        q = self.hit_queries[top]
        ndcg = np.sum(1 / np.log2(1 + ranks[top]) / self.ideal[q]) / self.n
        return {'Recall@100': self.recall(ranks), 'NDCG@10': float(ndcg),
                'HitRate@10': len(np.unique(q)) / self.n}


def optimize(train):
    def objective(trial):
        weights = [trial.suggest_float(s, 0.05, 5., log=True) if s != 'cosine' else 1.
                   for s in SOURCES]
        return train.recall(train.ranks(weights))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=SEED))
    study.enqueue_trial({s: 1. for s in SOURCES if s != 'cosine'})
    study.optimize(objective, n_trials=TRIALS)
    return np.array([study.best_params.get(s, 1.) for s in SOURCES])


def compare(folder, out):
    out.mkdir(exist_ok=True, parents=True)
    train = Pool(folder/'train.npz', 'train')
    variants = {'equal': np.ones(len(SOURCES)), 'optuna': optimize(train)}
    val = Pool(folder/'val.npz', 'val')
    if train.cutoff + 24 * 3600 * 1_000_000 > val.cutoff:
        raise ValueError('Пересечение периодов разметки')
    rows = []
    for name, weights in variants.items():
        scores = val.report(weights)
        rows.append(dict(model=name, train_recall=train.recall(train.ranks(weights)),
                         **scores, **{k+'_all': v*val.n/val.total for k,v in scores.items()}))
    pl.DataFrame({'source': SOURCES, **variants}).write_csv(out/'rrf_weights.csv')
    pl.DataFrame(rows).write_csv(out/'rrf_comparison.csv')
    print(pl.DataFrame(rows))


if __name__ == '__main__':
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for split in ('train', 'val'):
            collect_pool(split, folder/f'{split}.npz')
        compare(folder, RRF)
