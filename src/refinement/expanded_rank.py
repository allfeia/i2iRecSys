import numpy as np
import polars as pl
import lightgbm as lgb
from .train import Groups, targets, DAY, ROOT, read, scale, learn
from .expand import DEST


def fit(days, binary):
    g = Groups(read(DEST,days).sort('request_id','candidate_rank')) if binary else learn(DEST,days)
    data = lgb.Dataset(g.x,label=g.y,group=g.sizes,feature_name=g.names)
    params = dict(objective='binary' if binary else 'lambdarank',max_depth=6,num_leaves=35,
                  learning_rate=0.055,feature_fraction=0.78,lambda_l2=3,min_data_in_leaf=120,
                  seed=51 if binary else 42,deterministic=True,force_col_wise=True,num_threads=5,verbosity=-1,
                  lambdarank_truncation_level=11)
    return lgb.train(params,data,num_boost_round=165 if binary else 145)


def run():
    report = ROOT/'results/expanded'
    report.mkdir(parents=True,exist_ok=True)
    rows = []
    for d in [2,1]:
        frame = read(DEST,[d]).sort('request_id','candidate_rank')
        valid = Groups(frame)
        truth = targets('train',-d*DAY) if d==2 else targets('val')
        scores = []
        for binary in [True,False]:
            model = fit(range(4,d,-1),binary)
            values = model.predict(valid.x,raw_score=True,num_threads=5)
            scores.append(scale(values,valid.group,valid.sizes))
            print(d,binary,valid.evaluate(values,truth),flush=True)
        for weight in [0,0.5,1]:
            values = weight*scores[0]+(1-weight)*scores[1]
            for extended in [False,True]:
                use = values if extended else np.where(frame['candidate_rank'].to_numpy()>100,-1e6,values)
                rows.append(dict(day=29-d,binary_weight=weight,expanded=extended,**valid.evaluate(use,truth)))
        pl.DataFrame(rows).write_csv(report/'validation.csv')
        del frame, valid


if __name__ == '__main__':
    run()
