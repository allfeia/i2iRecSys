import polars as pl
from .neighbors import DATA, ROOT, SPLITS, CLEAN, DAY, T, M, U, I, Q, KEY, c, read, requests, MARKET, V, F, HOUR

INTENT = ROOT/'data/intent'


def build(d):
    cut = -d*DAY
    frame = read(DATA,[d])
    q = requests('test' if d==0 else 'val' if d==1 else 'train',frame)
    result = transform(d, frame, q)
    result.write_parquet(INTENT / f'day{cut}.parquet')
    print(d, result.shape, flush=True)


def transform(d, frame, q):
    cut = -d * DAY
    events = (pl.scan_parquet(CLEAN/'history_final.parquet').filter(T<cut)
              .join(q.lazy().select(U).unique(),on=U,how='semi').collect(engine='streaming')
              .sort(U,'event_time_offset_us',I,'event_type'))
    delta = (T-T.shift().over(U))/1e6
    logs = (events.with_columns(((T.shift(-1).over(U)-T)/1e6).clip(0,600).alias('seconds'),
             ((delta>1800)|delta.is_null()).alias('begin'))
           .with_columns(c('begin').cum_sum().over(U).alias('session')).join(q,on=MARKET)
           .sort(Q,'event_time_offset_us',I,'event_type'))
    age = (cut-T)/HOUR
    logs = logs.with_columns(age.alias('ago'),(c('session')==c('session').max().over(Q)).alias('current'),
                (c(I).cum_count(reverse=True).over(Q)).alias('back'),
                M.reverse().cum_sum().reverse().over(Q).alias('later_messages'))
    seconds = c('seconds')
    rec = (logs.group_by(KEY).agg(
        c('back').min().alias('steps_since'),c('back').filter(F).min().alias('steps_fav'),
        c('later_messages').min().alias('after_count'),c('session').n_unique().alias('visits'),
        c('current').sum().alias('last_session_events'),c('ago').filter(F).max().alias('first_favorite'),
        seconds.filter(F).last().alias('after_favorite'),seconds.filter(V).first().alias('first_dwell'),
        seconds.filter(V).clip(0,120).mean().alias('average_dwell'),
        c('ago').filter(V).min().alias('last_view'),T.filter(F).count().alias('fav_count'),
        (seconds>25).filter(V).sum().alias('deep_views'),(seconds<4).filter(V).sum().alias('skips')))
    habits = logs.group_by(Q).agg(M.sum().alias('prior_contacts'),F.sum().alias('prior_saves'),
        V.sum().alias('prior_views'),c('session').n_unique().alias('sessions'),
        (M&c('current')).sum().alias('recent_sends'),seconds.filter(V).quantile(0.75).alias('p75'),
        c('ago').filter(M).min().alias('since_message'))
    rec = rec.join(habits,on=Q).with_columns(
        (c('first_favorite')-c('last_view')).alias('return_gap'),
        (c('last_view')-c('since_message')).alias('message_gap'),
        (c('average_dwell')/(1+c('p75'))).alias('dwell_ratio'),
        c('first_favorite').rank('dense').over(Q).alias('favorite_order'))
    result = (frame.join(rec.drop(habits.columns[1:]),on=KEY,how='left').join(habits,on=Q,how='left')
        .with_columns(((c('letters')+0.2)/(c('audience')+4)).alias('quality'),
            ((c('sent24')+0.2)/(c('daily')+3)).alias('recent_quality'),
            (c('hot')/(1+c('daily'))).alias('acceleration'),
            ((c('likes')+1)/(c('audience')+10)).alias('like_share'),
            (c('support')/(0.00001+c('support').max().over(Q))).alias('affinity'),
            (c('write_support')/(0.00001+c('support'))).alias('peer_conversion'),
            (c('close_support')/(0.00001+c('support'))).alias('close_share'),
            (c('graph_score')/(0.00001+c('graph_score').max().over(Q))).alias('normalized_graph'),
            ((1+c('prior_contacts'))/(10+c('prior_views'))).alias('habit'))
        .with_columns([c(name).rank('min',descending=True).over(Q).alias(name+'_place')
                       for name in ['contacts','quality','recent_quality','daily','hot','write_support',
                                    'save_support','close_support','total_seconds','views','duration','first_dwell']]))
    return result.sort(Q,'candidate_rank',I)


if __name__ == '__main__':
    INTENT.mkdir(exist_ok=True)
    for d in [4,3,2,1,0]:
        build(d)
