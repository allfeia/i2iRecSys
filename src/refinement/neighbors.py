import polars as pl
from .expand import DEST, read, requests, ROOT, CLEAN, DAY, T, M, V, F, U, I, Q, HOUR, MARKET, c, SPLITS, KEY

DATA = ROOT/'data/neighbors'
GROUP = MARKET[1:]
L = 'location_id'
A = 'anchor_item_id'
K = 'qid'


def prepare(q, cut):
    h = pl.scan_parquet(CLEAN/'history_final.parquet').filter(T<cut)
    log = (h.filter(T>=cut-7*DAY).join(q.lazy().select(GROUP).unique(),on=GROUP,how='semi')
           .collect(engine='streaming'))
    if cut:
        cards = log.sort('event_time_offset_us',*GROUP,L).unique(I,keep='last').select(I,*GROUP,L)
    else:
        cards = pl.read_parquet(CLEAN/'catalog_final.parquet').select(I,*GROUP,L)
    events = (log.group_by(U,I).agg(V.sum().alias('n'),F.any().alias('f'),M.any().alias('m'),
        ((cut-T.max())/HOUR).cast(pl.Float32).alias('hours')))
    del log
    stats = (events.group_by(I).agg(pl.len().alias('audience'),c('m').sum().alias('letters'),
        c('f').sum().alias('likes'),c('hours').min().alias('idle'),c('hours').max().alias('span'),
        (c('hours')<=6).sum().alias('hot'),(c('hours')<=24).sum().alias('daily'),
        (c('m') & (c('hours')<=24)).sum().alias('sent24'),
        (c('f') & (c('hours')<=24)).sum().alias('liked24'))
        .join(cards,on=I).with_columns(((c('letters')+0.4)/(c('audience')+6)).alias('response')))
    events = events.join(stats.select(I,*GROUP,'audience'),on=I)
    events = events.with_columns(pl.len().over(MARKET).alias('width'))
    blocked = (h.filter(M).select(U,I).join(q.lazy().select(U).unique(),on=U,how='semi')
               .collect(engine='streaming').join(q.select(K,U),on=U).select(K,I))
    return events,stats,blocked


def similar(q, events):
    seeds = (q.join(events,on=MARKET)
             .with_columns(((1+2*c('m')+1.5*c('f')+0.4*(c('n')>1)+0.5*(c(I)==c(A))) /
                           ((1+c('hours')/16)**0.7*(3+c('audience'))**0.48)).alias('weight'))
             .sort(K,'weight',I,descending=[False,True,False]).group_by(K).head(35)
             .select(K,I,c(U).alias('owner'),'weight',c('hours').alias('when')))
    overlap = seeds.join(events,on=I).filter(c('owner')!=c(U))
    affinity = c('weight')*(1+0.5*c('m')+0.4*c('f'))/(1+(c('hours')-c('when')).abs()/48)**0.35
    return (overlap.group_by(K,U).agg(affinity.sum().alias('match'),pl.len().alias('shared'),
            c('width').first(),c('hours').sort_by('weight',I).last().alias('pivot'))
            .with_columns((c('match')*(c('shared')**0.5)/(5+c('width'))**0.72).alias('sim'))
            .sort(K,'sim',U,descending=[False,True,False]).group_by(K).head(100))


def candidates(q, events, stats, blocked, base):
    peers = similar(q,events)
    distance = (c('hours')-c('pivot')).abs()
    signal = c('sim')/(1+distance/2)**0.4/(1+c('hours')/24)**0.5
    paths = (peers.join(events,on=U).filter((c('width')<=400)|(distance<12)|c('m')|c('f'))
             .with_columns(signal.alias('signal')))
    w = c('signal')
    graph = paths.group_by(K,I).agg(pl.len().alias('neighbors'),w.sum().alias('support'),
        w.max().alias('strongest'),c('shared').max().alias('max_shared'),
        w.filter(c('f')).sum().alias('save_support'),w.filter(c('m')).sum().alias('write_support'),
        w.filter(c('hours')<c('pivot')).sum().alias('next_support'),
        w.filter(distance<0.25).sum().alias('close_support'),c('m').sum().alias('peer_writes'),
        c('f').sum().alias('peer_saves'),distance.min().alias('min_gap'))
    graph = (graph.join(stats,on=I).join(q.select(K,A,'home'),on=K)
             .filter(c(I)!=c(A)).join(blocked,on=[K,I],how='anti')
             .with_columns(((c('support')+3*c('write_support')+c('save_support')+0.5*c('close_support'))*
                (1+0.45*(c('home')==c(L)))*(1+3*c('response'))/(3+c('audience'))**0.25).alias('graph_score'))
             .sort(K,'graph_score',I,descending=[False,True,False])
             .with_columns(c(I).cum_count().over(K).alias('graph_rank')))
    add = graph.join(base,on=[K,I],how='anti').group_by(K).head(55).select(K,I)
    return pl.concat([base,add]).join(graph.drop(A,'home',*[name for name in stats.columns if name!=I]),on=[K,I],how='left')


def build(d):
    cut = -d*DAY
    split = 'test' if not d else 'val' if d==1 else 'train'
    base = read(DEST,[d])
    q = requests(split,base)
    result = transform(d, base, q)
    result.write_parquet(DATA / f'day{cut}.parquet')
    print(d, result.shape, flush=True)


def transform(d, base, q):
    cut = -d * DAY
    split = 'val' if d == 1 else 'train'
    q = q.sort(Q).with_row_index(K)
    events,stats,blocked = prepare(q,cut)
    q = q.join(stats.select(c(I).alias(A),c(L).alias('home')),on=A,how='left')
    print(d,'prepared',events.height,flush=True)
    b = base.select(KEY).join(q.select(Q,K),on=Q).select(K,I)
    chunks = []
    for part in q.partition_by(GROUP):
        group = events.filter((c(GROUP[0])==part[GROUP[0]][0]) & (c(GROUP[1])==part[GROUP[1]][0]))
        items = stats.filter((c(GROUP[0])==part[GROUP[0]][0]) & (c(GROUP[1])==part[GROUP[1]][0]))
        for batch in part.iter_slices(200):
            pool = b.join(batch.select(K),on=K,how='semi')
            chunks.append(candidates(batch,group,items,blocked,pool))
    pairs = (pl.concat(chunks).join(q.select(K,Q,'home'),on=K).drop(K).join(stats.drop(GROUP),on=I,how='left')
             .with_columns((c('home')==c(L)).alias('near')).drop('home',L))
    result = pairs.join(base,on=KEY,how='left').with_columns(c('cutoff_us').fill_null(cut),
        c('candidate_rank').fill_null((c('graph_rank').clip(1,110)+140).cast(pl.UInt8)))
    if d:
        labels = pl.read_parquet(SPLITS/split/'targets.parquet').select(KEY).unique()
        result = result.drop('target').join(labels.with_columns(pl.lit(1,dtype=pl.UInt8).alias('target')),on=KEY,how='left').with_columns(c('target').fill_null(0))
        print(d,'new hits',result.filter(c('candidate_rank')>140)['target'].sum(),flush=True)
    return result.sort(Q,'candidate_rank',I)


if __name__ == '__main__':
    DATA.mkdir(exist_ok=True)
    for day in [1,4,3,2,0]:
        build(day)
