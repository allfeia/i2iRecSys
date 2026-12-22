import numpy as np
import polars as pl
import lightgbm as lgb
from .train import Groups, targets, DAY, ROOT, read, scale, learn
from .expand import DEST


def fit(days, binary, folder=DEST):
    g = Groups(read(folder,days).sort('request_id','candidate_rank')) if binary else learn(folder,days)
    data = lgb.Dataset(g.x,label=g.y,group=g.sizes,feature_name=g.names)
    params = dict(objective='binary' if binary else 'lambdarank',max_depth=6,num_leaves=35,
                  learning_rate=0.055,feature_fraction=0.78,lambda_l2=3,min_data_in_leaf=120,
                  seed=51 if binary else 42,deterministic=True,force_col_wise=True,num_threads=5,verbosity=-1,
                  lambdarank_truncation_level=11)
    return lgb.train(params,data,num_boost_round=165 if binary else 145)


def run(folder=DEST, report=ROOT/'results/expanded', limit=100):
    report.mkdir(parents=True,exist_ok=True)
    rows = []
    for d in [2,1]:
        frame = read(folder,[d]).sort('request_id','candidate_rank')
        valid = Groups(frame)
        truth = targets('train',-d*DAY) if d==2 else targets('val')
        scores = []
        for binary in [True,False]:
            model = fit(range(4,d,-1),binary,folder)
            values = model.predict(valid.x,raw_score=True,num_threads=5)
            scores.append(scale(values,valid.group,valid.sizes))
            print(d,binary,valid.evaluate(values,truth),flush=True)
        for weight in [0,0.5,1]:
            values = weight*scores[0]+(1-weight)*scores[1]
            for extended in [False,True]:
                use = values if extended else np.where(frame['candidate_rank'].to_numpy()>limit,-1e6,values)
                rows.append(dict(day=29-d,binary_weight=weight,expanded=extended,**valid.evaluate(use,truth)))
            if weight==0.5:
                ranked = frame.select('request_id','item_id','target','candidate_rank').with_columns(pl.Series('score',values))
                top = ranked.sort('request_id','score','candidate_rank','item_id',descending=[False,True,False,False]).group_by('request_id').head(10)
                print('Дополнительные цели в десятке',top.filter(pl.col('candidate_rank')>limit)['target'].sum(),flush=True)
                top.write_parquet(folder/f'top{d}.parquet')
        pl.DataFrame(rows).write_csv(report/'validation.csv')
        del frame, valid


if __name__ == '__main__':
    run()
