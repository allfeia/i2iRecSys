import numpy as np
import polars as pl
from .neighbors import DATA, ROOT, SPLITS, DAY, Q, I, KEY, c, read, requests, CLEAN, A, L, GROUP


def ceiling(d):
    split = 'val' if d==1 else 'train'
    truth = pl.read_parquet(SPLITS/split/'targets.parquet').group_by(Q).len()
    pairs = read(DATA,[d]).select(*KEY,'candidate_rank','target')
    ranked = pl.read_parquet(DATA/f'top{d}.parquet')
    gain = np.r_[0,(1/np.log2(np.arange(2,12))).cumsum()]
    results = []
    for version,limit in [('v4',140),('v5',250)]:
        counts = pairs.group_by(Q).agg(c('target').filter(c('candidate_rank')<=limit).sum().alias('found')).join(truth,on=Q)
        best = gain[counts['found'].to_numpy().clip(0,10)]/gain[counts['len'].to_numpy().clip(1,10)]
        results.append(dict(day=29-d,pool=version,ideal_ndcg=float(best.mean()),
                            no_hit=int((counts['found']==0).sum())))
    print('Новых целей в десятке',ranked.filter(c('candidate_rank')>140)['target'].sum())
    return results


def cold():
    history = pl.scan_parquet(CLEAN/'history_final.parquet')
    cards = pl.scan_parquet(CLEAN/'catalog_final.parquet')
    unseen = cards.join(history.select(I).unique(),on=I,how='anti').group_by(*GROUP,L).len().collect(engine='streaming')
    queries = requests('test',read(DATA,[0]).select(Q)).join(cards.select(I,L).collect(),left_on=A,right_on=I)
    return queries.join(unseen,on=[*GROUP,L],how='left')['len'].fill_null(0).median()


if __name__ == '__main__':
    pl.DataFrame(ceiling(2)+ceiling(1)).write_csv(ROOT/'results/neighbors/ceiling.csv')
    print('Медиана числа карточек без событий в локации и микрокатегории',cold())
