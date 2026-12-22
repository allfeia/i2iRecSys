import numpy as np
import polars as pl
import lightgbm as lgb
from .expanded_rank import fit, ROOT, DEST, read, scale
from .check_answer import check
from src.paths import RAW
from src.features.build import feature_columns

MODELS = ROOT/'models/expanded'


def train(folder=DEST, models=MODELS):
    models.mkdir(parents=True,exist_ok=True)
    for binary in [False,True]:
        model = fit([4,3,2,1],binary,folder)
        model.save_model(str(models/f'{int(binary)}.txt'))
        print(model.params['objective'],flush=True)


def forecast(folder=DEST, models=MODELS, path=ROOT/'answer_v4.csv', limit=100, paths=None):
    requests = pl.read_parquet(RAW/'requests.parquet',columns=['request_id'])
    frame = read(folder,[0]).sort('request_id','candidate_rank')
    sizes = frame.group_by('request_id',maintain_order=True).len()['len'].to_numpy()
    group = np.repeat(np.arange(len(sizes)),sizes)
    names = feature_columns(frame)
    x = frame.select(pl.col(names).cast(pl.Float32)).to_numpy()
    scores = []
    if paths is None:
        paths = [models/f'{i}.txt' for i in [0,1]]
    for file in paths:
        model = lgb.Booster(model_file=str(file))
        if model.feature_name()!=names:
            raise ValueError('Изменились признаки')
        raw = model.predict(x,raw_score=True,num_threads=5)
        scores.append(scale(raw,group,sizes))
    pairs = frame.select('request_id','item_id','candidate_rank')
    scored = pairs.with_columns(pl.Series('score',np.mean(scores,axis=0)))
    top = (scored.sort(['request_id','score','candidate_rank'],descending=[False,True,False])
           .group_by('request_id').head(10))
    print('Новых кандидатов в выдаче',top.filter(pl.col('candidate_rank')>limit).height)
    answer = top.group_by('request_id').agg(pl.col('item_id').cast(pl.String).str.join(' ').alias('item_ids'))
    requests.join(answer,on='request_id',how='left',maintain_order='left').write_csv(path,quote_style='never')
    check(path)


if __name__ == '__main__':
    train()
    forecast()
