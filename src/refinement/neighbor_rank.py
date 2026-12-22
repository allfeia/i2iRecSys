import polars as pl
from .neighbors import DATA, ROOT
from .expanded_rank import run
from .expanded_coverage import report
from .finalize import train, forecast

RESULTS = ROOT/'results/neighbors'
MODELS = ROOT/'models/neighbors'


if __name__ == '__main__':
    RESULTS.mkdir(parents=True,exist_ok=True)
    pl.concat([report(d,DATA,140) for d in [2,1]]).write_csv(RESULTS/'coverage.csv')
    run(DATA,RESULTS,140)
    train(DATA,MODELS)
    forecast(DATA,MODELS,ROOT/'answer_v5.csv',140)
