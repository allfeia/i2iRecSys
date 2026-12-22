import polars as pl
from .network import OUT, read, Q, I, U, T, V, F, CLEAN, DAY
from src.paths import SPLITS


def coverage():
    folder = SPLITS / 'val'
    truth = pl.read_parquet(folder / 'targets.parquet').select(Q,I).unique()
    queries = pl.read_parquet(folder / 'requests.parquet').join(truth,on=Q,how='semi')
    history = pl.scan_parquet(CLEAN / 'history_final.parquet')
    previous = (history.filter((T < -DAY) & (V | F)).join(queries.lazy().select(U).unique(),on=U,how='semi')
                .select(U,I,T).collect(engine='streaming').group_by(U,I).agg(T.max())
                .sort(U,'event_time_offset_us',I,descending=[False,True,False]).group_by(U).head(200))
    pool = read(OUT,[1]).select(Q,I,'candidate_rank','edges')
    extra = queries.join(previous,on=U).select(Q,I).join(pool,on=[Q,I],how='anti')
    hits = truth.join(extra,on=[Q,I],how='semi')
    print('Дополнительные цели из 200 последних карточек',hits.height,'из',truth.height)
    print('Доля запросов с целями',queries.height/pl.read_parquet(folder/'requests.parquet').height)
    for d in [1,0]:
        rows = read(OUT,[d]).filter(pl.col('candidate_rank')<=10)
        print(d,rows.select((pl.col('item_views_7d')==0).mean(),pl.col('market_views').median(),
                            pl.col('anchor_age_h').mean(),pl.col('ui_favorite').mean()).row(0))
    for name, candidates in [('base',pool),('edges',pool.sort(Q,'edges','candidate_rank',descending=[False,True,False]).group_by(Q).head(20)),('rank',pool.filter(pl.col('candidate_rank')<=20))]:
        print(name,truth.join(candidates,on=[Q,I],how='semi').height/truth.height)


if __name__ == '__main__':
    coverage()
