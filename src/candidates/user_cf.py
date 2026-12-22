from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix

from src.candidates.retrieval import recent_pairs, rank_rows
from src.candidates.source_data import batches, partition_events, requests_for
from src.paths import SPLITS
from src.preprocessing.split import DAY


def profile(q, events):
    cutoff = q.item(0, 'cutoff_us')
    people, u = np.unique(events['user_id'].to_numpy(), return_inverse=True)
    ids, i = np.unique(events['item_id'].to_numpy(), return_inverse=True)
    t = events['ts'].to_numpy()
    k = events['kind'].to_numpy()
    buyers = np.searchsorted(people, q['user_id'].to_numpy())
    anchors = np.searchsorted(ids, q['anchor_item_id'].to_numpy())
    shape = (len(people), len(ids))
    contacted = k == 2
    blocked = csr_matrix((np.ones(contacted.sum(), bool), (u[contacted], i[contacted])), shape=shape)[buyers]
    keep = recent_pairs(u, i, t, k, cutoff, len(ids))
    x = csr_matrix((np.ones(len(keep), np.float32), (u[keep], i[keep])), shape=shape)
    weights = np.exp2((t[keep] - cutoff) / DAY).astype(np.float32)
    recent = csr_matrix((weights, (u[keep], i[keep])), shape=shape)
    freq = np.bincount(x.indices, minlength=len(ids)).clip(1).astype(np.float32)
    norm = np.diff(x.indptr).clip(1).astype(np.float32)
    history = recent[buyers].multiply(1 / np.sqrt(freq)).tocsr()
    audience = x.multiply((1 / np.sqrt(norm))[:, None]).T.tocsr()
    candidates = recent.multiply(1 / np.sqrt(freq)).tocsr()
    result, strengths = [], []
    for a in range(0, len(q), 128):
        b = a + 128
        neighbours = history[a:b] @ audience
        scores = (neighbours @ candidates).tocsr()
        contacts = blocked[a:b]
        top, values = rank_rows(scores.indptr, scores.indices, scores.data, np.arange(scores.shape[0]),
                           contacts.indptr, contacts.indices, anchors[a:b], len(ids))
        result.append(top)
        strengths.append(values)
    ranked = np.vstack(result)
    rows, cols = np.nonzero(ranked >= 0)
    return pl.DataFrame({'request_id': q['request_id'].gather(rows),
                         'item_id': ids[ranked[rows, cols]],
                         'profile_rank': (cols + 1).astype(np.uint8),
                         'profile_score': np.vstack(strengths)[rows, cols]})


def collect(split, dest):
    queries = requests_for(split)
    day = queries.filter(pl.col('cutoff_us') == pl.col('cutoff_us').max())
    truth = pl.read_parquet(SPLITS / split / 'targets.parquet')
    sample = day.join(truth, on='request_id', how='semi')
    with TemporaryDirectory() as folder:
        groups, _ = partition_events(sample, folder)
        print(split, sample.height, flush=True)
        tables = [profile(q, e) for q, e in batches(groups, folder)]
    pl.concat(tables).write_parquet(dest)
    print(split, 'готово', flush=True)
