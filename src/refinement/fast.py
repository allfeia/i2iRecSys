import numpy as np
import polars as pl
import lightgbm as lgb
from .intent import INTENT, ROOT, Q, I, c, read
from src.ranking.data import Groups

MODELS = ROOT/'models/intent'


def fit(days, binary):
    parts = []
    for day in days:
        frame = read(INTENT,[day])
        if not binary:
            frame = frame.filter(c('target').max().over(Q)>0)
        sample = np.random.default_rng(128+day+int(binary)).random(frame.height)
        parts.append(frame.filter((c('target')>0)|pl.Series(sample<(0.18 if binary else 0.32))))
        del frame
    data = Groups(pl.concat(parts).sort(Q,'candidate_rank',I))
    del parts
    ds = lgb.Dataset(data.x,label=data.y,group=data.sizes,feature_name=data.names)
    params = dict(objective='binary' if binary else 'lambdarank',max_depth=6,num_leaves=35,
        learning_rate=0.07,feature_fraction=0.72,lambda_l2=4,min_data_in_leaf=90,
        seed=71 if binary else 53,deterministic=True,force_col_wise=True,num_threads=5,
        verbosity=-1,lambdarank_truncation_level=6,max_bin=100)
    return lgb.train(params,ds,num_boost_round=125)
