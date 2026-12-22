import polars as pl
from .neighbors import DATA, ROOT, SPLITS, CLEAN, DAY, T, M, U, I, Q, MARKET, A, KEY, c
from src.evaluation.metrics import ndcg_at_k


def compare(d):
    cutoff = -d*DAY
    folder = SPLITS/('val' if d==1 else 'train')
    queries = pl.read_parquet(folder/'requests.parquet').filter(c('cutoff_us')==cutoff)
    known = pl.read_parquet(folder/'targets.parquet').join(queries,on=Q,how='semi').select(KEY)
    history = pl.scan_parquet(CLEAN/'history_final.parquet')
    next_day = (history.filter(M & (T>=cutoff) & (T<cutoff+DAY)).select(*MARKET,I)
                .collect(engine='streaming').join(queries,on=MARKET).filter(c(I)!=c(A)).select(KEY).unique())
    seen = (history.filter(T<cutoff).select(I).join(next_day.lazy().select(I).unique(),on=I,how='semi')
            .unique().collect(engine='streaming'))
    cold = next_day.join(seen,on=I,how='anti')
    combined = pl.concat([known,cold]).unique()
    top = pl.read_parquet(DATA/f'top{d}.parquet').sort(Q,'score','candidate_rank',I,descending=[False,True,False,False])
    predictions = dict(top.group_by(Q).agg(I).iter_rows())
    rows = []
    for name,pairs in [('historical',known),('with_unseen',combined)]:
        truth = pairs.group_by(Q).agg(I)
        total = sum(ndcg_at_k(predictions.get(q,[]),items) for q,items in truth.iter_rows())
        rows.append(dict(day=29-d,catalog=name,queries=truth.height,targets=pairs.height,ndcg=total/truth.height))
    return rows


if __name__ == '__main__':
    report = pl.DataFrame(compare(2)+compare(1))
    report.write_csv(ROOT/'results/neighbors/catalog_gap.csv')
    print(report)
