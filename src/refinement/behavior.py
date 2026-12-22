import polars as pl
from src.paths import CLEAN, SPLITS, RAW
from src.preprocessing.split import HOUR, DAY

U, I, Q = 'user_id', 'item_id', 'request_id'
T = pl.col('event_time_offset_us')
V = pl.col('event_type') == 'view'
M = pl.col('event_type') == 'first_text_message'
F = pl.col('event_type') == 'favorite'
MARKET = [U, 'microcat_id', 'region_id']


def requests(split, pairs):
    if split == 'test':
        cards = pl.read_parquet(CLEAN / 'catalog_final.parquet', columns=[I, 'microcat_id', 'region_id'])
        q = pl.read_parquet(RAW / 'requests.parquet').join(cards, left_on='anchor_item_id', right_on=I)
    else:
        q = pl.read_parquet(SPLITS / split / 'requests.parquet')
    return q.join(pairs.select(Q).unique(), on=Q, how='semi').select(Q, *MARKET, 'anchor_item_id')


def session_features(history, queries, cutoff):
    users = queries.select(U).unique()
    events = (history.join(users.lazy(), on=U, how='semi').collect(engine='streaming')
              .sort(U, 'event_time_offset_us', I, 'event_type'))
    seconds = (T.shift(-1).over(U) - T) / 1e6
    events = events.with_columns(seconds.clip(0, 600).alias('dwell'),
                                 ((cutoff - T) / HOUR).alias('age'))
    events = events.join(queries, on=MARKET)
    age = pl.col('age')
    dwell = pl.col('dwell')
    recent = age <= 6
    summary = events.group_by(Q).agg(
        (recent & V).sum().alias('views6'),
        (recent & F).sum().alias('favs6'),
        (recent & M).sum().alias('messages6'),
        (M & (age <= 24)).sum().alias('messages24'),
        V.sum().alias('market_views'),
        M.sum().alias('market_messages'),
        F.sum().alias('market_favs'),
        age.filter(M).min().alias('last_contact_h'),
        age.filter(F).min().alias('last_fav_h'),
        dwell.filter(V).median().alias('median_seconds'),
        is_anchor().filter(V).sum().alias('anchor_views'),
        (is_anchor() & M).any().cast(pl.UInt8).alias('anchor_message'),
        (is_anchor() & F).any().cast(pl.UInt8).alias('anchor_fav'))
    ui = events.group_by(Q, I).agg(
        age.filter(V).max().alias('first_view_h'),
        dwell.filter(V).last().alias('last_seconds'),
        dwell.filter(V).max().alias('max_seconds'),
        dwell.filter(V).sum().alias('total_seconds'),
        (V & recent).sum().alias('views_pair6'),
        (V & (age < 1)).sum().alias('views_pair1'),
        (age.filter(V) / 24).floor().n_unique().alias('days_viewed'),
        (age.filter(V) / 0.5).floor().n_unique().alias('periods_viewed'))
    return summary, ui


def is_anchor():
    return pl.col(I) == pl.col('anchor_item_id')


def demand(history, pairs, cutoff):
    ids = pairs.select(I).unique()
    selected = (history.filter(T >= cutoff - 7 * DAY).select(I, 'event_type', T)
                .join(ids.lazy(), on=I, how='semi').collect(engine='streaming'))
    features = []
    for h in [1, 6, 24, 72]:
        for signal, name in [(V, 'views'), (M, 'contacts'), (F, 'favs')]:
            if h == 24 and name == 'views':
                continue
            features.append((signal & (T >= cutoff - h * HOUR)).sum().alias(f'item_{name}_{h}'))
    return selected.group_by(I).agg(*features,
        ((cutoff - T.filter(M).max()) / HOUR).alias('item_contact_age'),
        ((cutoff - T.filter(F).max()) / HOUR).alias('item_fav_age'))


def enrich(pairs, split, queries=None):
    cutoff = pairs['cutoff_us'].unique().item()
    history = pl.scan_parquet(CLEAN / 'history_final.parquet').filter(T < cutoff)
    if queries is None:
        queries = requests(split, pairs)
    summary, ui = session_features(history, queries, cutoff)
    items = demand(history, pairs, cutoff)
    c = pl.col
    frame = (pairs.join(summary, on=Q, how='left')
             .join(ui, on=[Q,I], how='left')
             .join(items, on=I, how='left')
             .with_columns(
                (c('ui_last_view_h') - c('anchor_age_h')).alias('view_gap_h'),
                (c('first_view_h') - c('ui_last_view_h')).alias('view_span_h'),
                (c('last_seconds') / (1 + c('median_seconds'))).alias('relative_seconds'),
                (c('ui_views') / (1 + c('market_views'))).alias('share_views'),
                (c('ui_last_view_h') - c('last_contact_h')).abs().alias('contact_gap'),
                (c('item_views_6') / (1 + c('item_views_24h'))).alias('recent_demand'),
                ((c('item_contacts_24') + 0.25) / (5 + c('item_views_24h'))).alias('contact_rate'),
                ((c('item_favorites_7d') + 0.25) / (5 + c('item_views_7d'))).alias('favorite_rate'),
                (c('item_last_event_h') - c('ui_last_event_h')).abs().alias('last_gap'),
                (c('ui_last_event_h') == c('item_last_event_h')).cast(pl.UInt8).alias('last_buyer'),
                (c('profile_score') / (1e-8 + c('profile_score').max().over(Q))).alias('relative_profile'),
                (c('ui_views').max().over(Q)).alias('max_views'),
                c('ui_favorite').sum().over(Q).alias('favorites_in_pool')))
    added = [name for name in frame.columns if name not in pairs.columns]
    return (frame.with_columns(pl.col(added).cast(pl.Float32).fill_null(-1))
            .sort(Q, 'candidate_rank'))
