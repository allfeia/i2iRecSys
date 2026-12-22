import numpy as np
import polars as pl
import lightgbm as lgb
from .intent import INTENT, ROOT, Q, I, c, read
from src.ranking.data import Groups
from src.paths import SPLITS

MODELS = ROOT/'models/weighted'


def train(days, index):
    parts = []
    objective = ['lambdarank','binary'][index]
    for d in days:
        frame = read(INTENT,[d])
        if index!=1:
            frame = frame.filter(c('target').max().over(Q)>0)
        sample = np.random.default_rng(888+index*10+d).random(frame.height)
        parts.append(frame.filter((c('target')>0)|pl.Series(sample<[0.50,0.17][index])))
        del frame
    frame = pl.concat(parts).sort(Q,'candidate_rank',I)
    del parts
    g = Groups(frame)
    del frame
    truth = pl.concat([pl.read_parquet(SPLITS/s/'targets.parquet').select(Q) for s in
                       (['train','val'] if 1 in days else ['train'])]).group_by(Q).len()
    count = dict(truth.iter_rows())
    gain = (1/np.log2(np.arange(2,12))).cumsum()
    weights = 1/gain[np.array([min(count[q],10)-1 for q in g.ids])]
    if index==0:
        weights *= gain[np.minimum(np.bincount(g.group,weights=g.y).astype(int),10)-1]
    ds = lgb.Dataset(g.x,label=g.y,group=g.sizes,feature_name=g.names,weight=weights[g.group])
    params = dict(objective=objective,max_depth=[5,7][index],num_leaves=[26,43][index],
                  learning_rate=0.06,feature_fraction=0.65,lambda_l2=3,min_data_in_leaf=110,
                  seed=100+index,deterministic=True,force_col_wise=True,num_threads=5,
                  verbosity=-1,lambdarank_truncation_level=10,max_bin=100)
    return lgb.train(params,ds,num_boost_round=[160,150][index])
