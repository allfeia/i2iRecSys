import polars as pl
from .behavior import U, I, Q, T, M, V, F, MARKET, requests, DAY, HOUR, CLEAN
from .train import read, DATA, ROOT

OUT = ROOT / 'data/network'
L = 'location_id'
c = pl.col


def network(d):
    frame = read(DATA, [d])
    cut = -d * DAY
    queries = requests('test' if not d else 'val' if d == 1 else 'train', frame)
    result = transform(d, frame, queries)
    result.write_parquet(OUT / f'day{cut}.parquet')
    print(d, result.shape, flush=True)


def transform(d, frame, queries):
    cut = -d * DAY
    history = pl.scan_parquet(CLEAN / 'history_final.parquet').filter(T < cut)
    actions = (history.join(queries.lazy().select(U).unique(), on=U, how='semi')
               .collect(engine='streaming').join(queries, on=MARKET))
    local = actions.group_by(Q, L).agg(V.sum().alias('local_views'), M.sum().alias('local_contacts'),
        F.sum().alias('local_favs'), ((cut - T.max()) / HOUR).alias('local_age'))
    seeds = (actions.group_by(Q, I).agg(T.max(), M.any().alias('sent'), F.any().alias('liked'))
             .sort(Q, 'event_time_offset_us', I, descending=[False, True, False])
             .group_by(Q).head(15).rename({I:'seed'}))
    recent = history.filter(T >= cut - 7 * DAY)
    ids = frame.select(I).unique()
    locations = (recent.select(I,L,T).join(ids.lazy(), on=I, how='semi').collect(engine='streaming')
                 .group_by(I).agg(c(L).sort_by(T,L).last()))
    buyers = (recent.filter(M).select(U,I,T).join(ids.lazy(), on=I, how='semi')
              .collect(engine='streaming').unique([U,I], keep='first', maintain_order=True))
    peers = (recent.select(U,I,T,'event_type').join(buyers.lazy().select(U).unique(), on=U, how='semi')
             .join(seeds.lazy().select('seed').unique(), left_on=I,right_on='seed',how='semi')
             .collect(engine='streaming').group_by(U,I).agg(T.min().alias('start'),
                 M.any().alias('wrote'), F.any().alias('saved')).rename({I:'seed'}))
    stats = []
    for part in queries.select(Q,U).iter_slices(1000):
        pool = frame.select(Q,I).join(part,on=Q).rename({U:'buyer'})
        links = (seeds.join(part.select(Q),on=Q).drop('event_time_offset_us')
                 .join(peers,on='seed').join(buyers,on=U).join(pool,on=[Q,I]).filter((c(U)!=c('buyer')) & (c(I)!=c('seed')))
                 )
        stats.append(links.group_by(Q,I).agg(pl.len().alias('edges'), c(U).n_unique().alias('peers'),
            c('wrote').sum().alias('co_contacts'), c('saved').sum().alias('co_saves'),
            c('sent').sum().alias('from_contact'), c('liked').sum().alias('from_favorite'),
            (T>c('start')).sum().alias('forward_edges')))
    extra = (frame.select(Q,I).join(locations,on=I,how='left').join(local,on=[Q,L],how='left')
             .drop(L).join(pl.concat(stats),on=[Q,I],how='left').fill_null(0))
    result = frame.join(extra,on=[Q,I]).with_columns(
        (c('edges')/(1+c('item_messages_7d'))).alias('edge_share'),
        (c('local_views')/(1+c('market_views'))).alias('location_share'))
    return result.sort(Q,'candidate_rank')


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    for d in [4,3,2,1,0]:
        network(d)
