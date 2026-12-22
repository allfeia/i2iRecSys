import numpy as np
import polars as pl

from src.evaluation.metrics import ndcg_at_k, hit_rate_at_k
from src.features.build import feature_columns
from src.paths import FEATURES, SPLITS


def read_pairs(split):
    rows = pl.scan_parquet(FEATURES / split / f'{split}.parquet')
    if split == 'train':
        ids = rows.filter(pl.col('target') == 1).select('request_id').unique()
    else:
        ids = pl.scan_parquet(SPLITS / split / 'targets.parquet').select('request_id').unique()
    return (rows.join(ids, on='request_id', how='semi')
            .collect(engine='streaming').sort('request_id', 'candidate_rank'))


def targets(split, cutoff=None):
    labels = pl.read_parquet(SPLITS / split / 'targets.parquet')
    if cutoff is not None:
        queries = pl.read_parquet(SPLITS / split / 'requests.parquet')
        labels = labels.join(queries.filter(pl.col('cutoff_us') == cutoff), on='request_id', how='semi')
    return dict(labels.group_by('request_id').agg('item_id').iter_rows())


class Groups:
    def __init__(self, frame):
        self.names = feature_columns(frame)
        self.x = frame.select(self.names).to_numpy().astype(np.float32)
        self.y = frame['target'].to_numpy()
        self.items = frame['item_id'].to_numpy()
        groups = frame.group_by('request_id', maintain_order=True).len()
        self.ids = groups['request_id'].to_list()
        self.sizes = groups['len'].to_numpy().astype(np.int32)
        self.group = np.repeat(np.arange(len(groups)), self.sizes)

    def evaluate(self, scores, truth):
        order = np.lexsort((-scores, self.group))
        ranked = np.split(self.items[order], self.sizes.cumsum()[:-1])
        predictions = dict(zip(self.ids, ranked))
        values = [(ndcg_at_k(predictions.get(q, []), items), hit_rate_at_k(predictions.get(q, []), items))
                  for q, items in truth.items()]
        ndcg, hit = np.mean(values, axis=0)
        return {'NDCG@10': float(ndcg), 'HitRate@10': float(hit)}
