import numpy as np
import polars as pl
import lightgbm as lgb
from .intent import INTENT, ROOT, Q, I, DAY, c, read
from .train import Groups, targets, scale
from .finalize import forecast

RESULTS = ROOT/'results/intent'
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


def run():
    RESULTS.mkdir(exist_ok=True,parents=True)
    MODELS.mkdir(exist_ok=True,parents=True)
    rows = []
    for d in [2,1]:
        valid = Groups(read(INTENT,[d]).sort(Q,'candidate_rank',I))
        truth = targets('train',-d*DAY) if d==2 else targets('val')
        scores = []
        for binary in [False,True]:
            model = fit(range(4,d,-1),binary)
            raw = model.predict(valid.x,raw_score=True,num_threads=5)
            scores.append(scale(raw,valid.group,valid.sizes))
        for weight in [0,0.5,1]:
            values = weight*scores[1]+(1-weight)*scores[0]
            rows.append(dict(day=29-d,binary_weight=weight,**valid.evaluate(values,truth)))
            print(rows[-1],flush=True)
        del valid
        pl.DataFrame(rows).write_csv(RESULTS/'validation.csv')
    for binary in [False,True]:
        model = fit([4,3,2,1],binary)
        model.save_model(str(MODELS/f'{int(binary)}.txt'))
    forecast(INTENT,MODELS,ROOT/'answer_v6.csv',140)


if __name__ == '__main__':
    run()
