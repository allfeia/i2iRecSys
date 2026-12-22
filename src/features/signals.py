import numpy as np
import polars as pl
from scipy.sparse import csr_matrix

from src.preprocessing.split import DAY, HOUR

TS = pl.col('ts')
V = pl.col('kind') == 0
F = pl.col('kind') == 1
M = pl.col('kind') == 2
PAIR = ['user_id', 'item_id']


def hours_since(expr, cutoff):
    return ((cutoff - expr) / HOUR).cast(pl.Float32).fill_null(-1)


def user_items(events, queries, cutoff):
    users = queries.select('user_id').unique()
    return events.join(users, on='user_id', how='semi').group_by(PAIR).agg(
        V.sum().alias('ui_views'),
        (V & (TS >= cutoff - DAY)).sum().alias('ui_views_24h'),
        F.any().cast(pl.UInt8).alias('ui_favorite'),
        hours_since(TS.max(), cutoff).alias('ui_last_event_h'),
        hours_since(TS.filter(V).max(), cutoff).alias('ui_last_view_h'),
        hours_since(TS.filter(F).max(), cutoff).alias('ui_last_favorite_h'),
        M.any().alias('contacted')
    )


def item_stats(events, cards, cutoff):
    activity = events.group_by('item_id').agg(
        V.sum().alias('item_views'),
        (V & (TS >= cutoff - DAY)).sum().alias('item_views_24h'),
        (V & (TS >= cutoff - 7 * DAY)).sum().alias('item_views_7d'),
        (M & (TS >= cutoff - 7 * DAY)).sum().alias('item_messages_7d'),
        (F & (TS >= cutoff - 7 * DAY)).sum().alias('item_favorites_7d'),
        hours_since(TS.min(), cutoff).alias('item_first_seen_h'),
        hours_since(TS.max(), cutoff).alias('item_last_event_h')
    )
    viewed = (
        events.filter((TS >= cutoff - 7 * DAY) & (V | M))
        .group_by(PAIR).agg(TS.filter(V).min().alias('view'), TS.filter(M).min().alias('message'))
        .filter(pl.col('view').is_not_null())
    )
    conversion = viewed.group_by('item_id').agg(
        pl.len().alias('item_viewers_7d'),
        (pl.col('message') >= pl.col('view')).sum().alias('item_converted_7d')
    )
    daily = pl.col('item_views_24h').cast(pl.Float32)
    previous = (pl.col('item_views_7d') - pl.col('item_views_24h')).cast(pl.Float32) / 6
    items = (
        cards.join(activity, on='item_id', how='left')
        .join(conversion, on='item_id', how='left')
        .with_columns(pl.col('item_first_seen_h','item_last_event_h').fill_null(-1))
        .fill_null(0)
        .with_columns(
            (pl.col('item_converted_7d') / pl.col('item_viewers_7d').clip(1)).cast(pl.Float32).alias('item_conversion_7d'),
            (daily.log1p() - previous.log1p()).cast(pl.Float32).alias('item_trend')
        )
    )
    return items, viewed.select(PAIR)


def add_similarity(frame, viewed, items):
    indexed = items.select('idx', 'item_id', 'market')
    buyers = viewed.join(indexed, on='item_id').select('idx','market','user_id')
    audiences = buyers.select('market','user_id').unique().with_row_index('buyer')
    pairs = buyers.join(audiences, on=['market','user_id'])
    x = csr_matrix((np.ones(pairs.height, np.int32), (pairs['idx'].to_numpy(), pairs['buyer'].to_numpy())),
                   shape=(len(items), len(audiences)))
    anchors = frame['anchor_idx'].to_numpy()
    candidates = frame['idx'].to_numpy()
    unique, inverse = np.unique(anchors, return_inverse=True)
    by_user = x.T.tocsr()
    counts = np.diff(x.indptr)
    common = np.zeros(len(frame), dtype=np.int32)
    for start in range(0, len(unique), 1024):
        end = start + 1024
        selected = np.flatnonzero((inverse >= start) & (inverse < end))
        overlap = x[unique[start:end]] @ by_user
        common[selected] = np.asarray(overlap[inverse[selected] - start, candidates[selected]]).ravel()
    norm = np.sqrt(counts[anchors].astype(np.float64) * counts[candidates])
    cosine = np.divide(common, norm, out=np.zeros(len(frame), np.float32), where=norm > 0)
    return frame.with_columns(pl.Series('ii_common_viewers_7d', common), pl.Series('ii_cosine_7d', cosine))


def build_features(requests, cards, events, pairs, cutoff):
    items, viewed = item_stats(events, cards, cutoff)
    items = items.with_row_index('idx')
    ui = user_items(events, requests, cutoff)
    anchors = items.select(pl.col('item_id').alias('anchor_item_id'), pl.col('idx').alias('anchor_idx'),
                           pl.col('item_viewers_7d').alias('anchor_viewers_7d'))
    q = requests.join(anchors, on='anchor_item_id')
    frame = (
        pairs.join(q, on='request_id')
        .join(items, on=['item_id','market'])
        .join(ui, on=PAIR, how='left')
        .with_columns(
            pl.col('ui_last_event_h','ui_last_view_h','ui_last_favorite_h').fill_null(-1),
            pl.col('ui_views','ui_views_24h','ui_favorite').fill_null(0),
            (pl.col('location_id') == pl.col('anchor_location_id')).cast(pl.UInt8).alias('same_location')
        )
    )
    if frame.height != pairs.height or frame['contacted'].any() or (frame['anchor_item_id'] == frame['item_id']).any():
        raise ValueError('Нарушена связь кандидата с запросом или фильтрами')
    frame = add_similarity(frame, viewed, items)
    return frame.drop('idx', 'anchor_idx', 'market', 'contacted', 'location_id', 'anchor_location_id',
                      'user_id', 'anchor_item_id','anchor_view_offset_us','microcat_id','region_id')
