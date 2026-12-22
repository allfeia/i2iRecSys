import polars as pl
from .network import OUT, read, requests, ROOT, CLEAN, DAY, T, M, V, F, U, I, Q, HOUR, MARKET, c
from src.paths import SPLITS

DEST = ROOT / 'data/expanded'
KEY = [Q,I]


def expand(d):
    base = read(OUT,[d])
    cut = -d*DAY
    split = 'test' if not d else 'val' if d == 1 else 'train'
    q = requests(split,base)
    result = transform(d, base, q)
    result.write_parquet(DEST / f'day{cut}.parquet')
    print(d, result.shape, flush=True)


def transform(d, base, q):
    cut = -d * DAY
    split = 'val' if d == 1 else 'train'
    h = pl.scan_parquet(CLEAN / 'history_final.parquet').filter(T<cut)
    log = (h.join(q.lazy().select(U).unique(),on=U,how='semi').collect(engine='streaming')
           .sort(U,'event_time_offset_us',I,'event_type'))
    log = log.with_columns(((T.shift(-1).over(U)-T)/1e6).clip(0,600).alias('seconds'))
    ui = log.group_by(U,I).agg(M.any().alias('sent'),F.any().alias('fav'),V.sum().alias('views'),
        ((cut-T.max())/HOUR).alias('age'),((cut-T.filter(F).max())/HOUR).alias('fav_age'),
        c('seconds').filter(V).sum().alias('duration'))
    ui = ui.filter(~c('sent')).drop('sent')
    if d:
        cards = (h.select(I,*MARKET[1:],T).join(ui.lazy().select(I).unique(),on=I,how='semi')
                 .collect(engine='streaming').sort('event_time_offset_us',*MARKET[1:]).unique(I,keep='last').drop(T.meta.output_name()))
    else:
        cards = pl.read_parquet(CLEAN/'catalog_final.parquet').select(I,*MARKET[1:])
    seen = (ui.join(cards,on=I).join(q,on=MARKET).filter(c(I)!=c('anchor_item_id'))
            .select(Q,I,'views','fav','age','fav_age','duration')
            .sort(Q,'age',I).with_columns(c(I).cum_count().over(Q).alias('position')))
    extra = (seen.join(base.select(KEY),on=KEY,how='anti')
             .sort(Q,'fav','age',I,descending=[False,True,False,False])
             .group_by(Q).head(40).select(KEY)
             .with_columns((100+c(I).cum_count().over(Q)).cast(pl.UInt8).alias('candidate_rank'),
                           pl.lit(cut,dtype=pl.Int64).alias('cutoff_us')))
    if d:
        truth = pl.read_parquet(SPLITS/split/'targets.parquet').select(KEY).unique()
        extra = extra.join(truth.with_columns(pl.lit(1,dtype=base.schema['target']).alias('target')),on=KEY,how='left').fill_null(0)
        print(d,extra.height,extra['target'].sum(),flush=True)
    pairs = pl.concat([base,extra],how='diagonal').join(seen,on=KEY,how='left')
    ids = pairs.select(I).unique()
    recent = (h.filter(T>=cut-3*DAY).select(U,I,T,'event_type').collect(engine='streaming')
              .sort(U,'event_time_offset_us',I,'event_type'))
    recent = recent.with_columns(((T.shift(-1).over(U)-T)/1e6).alias('gap'),
                                 M.sum().over(U).alias('writes'),V.sum().over(U).alias('activity'))
    selected = recent.join(ids,on=I,how='semi')
    gap = c('gap').filter(V)
    stats = selected.group_by(I).agg(V.sum().alias('traffic'),M.sum().alias('contacts'),F.sum().alias('saves'),
        gap.clip(0,300).mean().alias('mean_time'),gap.median().alias('median_time'),
        (gap>30).mean().alias('long_share'),(gap<4).mean().alias('skip_share'),
        (c('writes')>0).filter(V).mean().alias('writer_share'),
        c('activity').filter(V).median().alias('viewer_activity'),
        ((cut-T.max())/HOUR).alias('last_seen'))
    result = pairs.join(stats,on=I,how='left').sort(Q,'candidate_rank')
    return result


if __name__ == '__main__':
    DEST.mkdir(exist_ok=True)
    for d in [4,3,2,1,0]:
        expand(d)
