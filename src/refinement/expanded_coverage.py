import polars as pl
from .expand import DEST, read, Q, c, SPLITS, ROOT


def report(d, folder=DEST, limit=100):
    rows = read(folder,[d])
    folder = SPLITS/('val' if d==1 else 'train')
    truth = pl.read_parquet(folder/'targets.parquet').group_by(Q).len()
    totals = rows.group_by(Q).agg(
        c('target').sum().alias('hits'),
        c('target').filter(c('candidate_rank')<=limit).sum().alias('base'),
        c('target').filter(c('candidate_rank')>limit).sum().alias('plus')).join(truth,on=Q)
    return totals.select(pl.lit(29-d).alias('day'),
        (c('hits')/c('len')).mean().alias('recall_expanded'),
        (c('base')/c('len')).mean().alias('recall_base'),
        c('plus').sum().alias('added_targets'),
        ((c('base')==0)&(c('plus')>0)).sum().alias('new_hits'))


if __name__ == '__main__':
    folder = ROOT/'results/expanded'
    folder.mkdir(exist_ok=True,parents=True)
    pl.concat([report(2),report(1)]).write_csv(folder/'coverage.csv')
