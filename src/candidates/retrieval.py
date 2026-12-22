import numpy as np
from implicit.cpu.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix

from src.preprocessing.split import DAY, HOUR

SOURCES = ('history', 'popularity', 'cosine', 'bm25', 'covisit', 'view_message', 'als')
K = 100


def recent_pairs(users, items, times, kinds, cutoff, n_items):
    views = np.flatnonzero((kinds == 0) & (times >= cutoff - 7 * DAY))[::-1]
    pair = users[views].astype(np.int64) * n_items + items[views]
    first = np.unique(pair, return_index=True)[1]
    last_views = views[np.sort(first)]
    buyer = users[last_views]
    keep = np.ones(len(buyer), dtype=bool)
    keep[40:] = buyer[40:] != buyer[:-40]
    return last_views[keep][::-1]


def transitions(users, items, times, kinds, anchor_index, cutoff):
    starts = np.flatnonzero((anchor_index[items] >= 0) & (kinds == 0) & (times >= cutoff - 14 * DAY))
    edges = []
    for step in range(1, 31):
        starts = starts[starts + step < len(items)]
        ends = starts + step
        starts = starts[(users[starts] == users[ends]) & (times[ends] - times[starts] <= DAY)]
        if not len(starts):
            break
        ends = starts + step
        gap = times[ends] - times[starts]
        valid = (gap > 0) & (items[ends] != items[starts])
        valid &= (kinds[ends] == 2) | ((step <= 8) & (kinds[ends] == 0) & (gap <= HOUR))
        edges.append(starts[valid] * 32 + step)
    if not edges:
        return np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.float32)
    i, distance = divmod(np.sort(np.concatenate(edges)), 32)
    j = i + distance
    message = kinds[j] == 2
    decay = np.where(message, HOUR, HOUR / 6)
    weight = 1 / (1 + (times[j] - times[i]) / decay)
    return anchor_index[items[i]], items[j] + message.astype(np.int32) * len(anchor_index), weight.astype(np.float32)


def rank_rows(indptr, indices, data, lookup, blocked_ptr, blocked_items, anchors, n_items):
    out = np.full((len(lookup), K), -1, np.int32)
    scores = np.zeros_like(out, dtype=np.float32)
    blocked = np.full(n_items, -1, np.int32)
    for i, row in enumerate(lookup):
        a, b = indptr[row:row+2]
        if a == b:
            continue
        blocked[anchors[i]] = i
        blocked[blocked_items[blocked_ptr[i]:blocked_ptr[i+1]]] = i
        ids = indices[a:b]
        values = data[a:b]
        valid = np.flatnonzero((blocked[ids] != i) & (values > 0))
        order = np.lexsort((ids[valid], -values[valid]))[:K]
        top = valid[order]
        out[i, :len(top)] = ids[top]
        scores[i, :len(top)] = values[top]
    return out, scores


def fuse(ranks, scores, n_items, weights):
    n = ranks.shape[1]
    result = np.full((n, K), -1, np.int32)
    features = np.zeros_like(ranks, dtype=np.uint8)
    values = np.zeros_like(scores)
    total = np.zeros((n, K), np.float32)
    for start in range(0, n, 512):
        block = ranks[:, start:start+512]
        s, q, j = np.nonzero(block >= 0)
        pairs, inverse = np.unique(q * n_items + block[s, q, j], return_inverse=True)
        if not len(pairs):
            continue
        sums = np.bincount(inverse, weights=weights[s] / (21 + j))
        query, item = divmod(pairs, n_items)
        order = np.lexsort((item, -sums, query))
        offsets = np.bincount(query).cumsum()
        place = np.arange(len(order)) - (offsets[query[order]] - np.bincount(query)[query[order]])
        chosen = order[place < K]
        cols = place[place < K]
        rows = query[chosen] + start
        result[rows, cols] = item[chosen]
        total[rows, cols] = sums[chosen]
        where = np.full(len(pairs), -1, np.int32)
        where[chosen] = cols
        keep = where[inverse] >= 0
        pos = where[inverse[keep]]
        source, row = s[keep], q[keep] + start
        features[source, row, pos] = j[keep] + 1
        values[source, row, pos] = scores[source, row, j[keep]]
    return result, total, features, values


def collaborative(x, anchors):
    item_users = x.T.tocsr()
    frequency = np.diff(item_users.indptr)
    cosine = item_users.multiply((1 / np.sqrt(frequency.clip(1)))[:, None]).tocsr()
    similarity = cosine[anchors] @ cosine.T

    user_freq = np.diff(x.indptr)
    idf = np.log1p((x.shape[1] - user_freq + 0.5) / (user_freq + 0.5))
    norm = 2.2 / (1 + 1.2 * (0.25 + 0.75 * frequency / max(frequency.mean(), 1)))
    weighted = item_users.multiply(idf).multiply(norm[:, None]).tocsr()
    return similarity, weighted[anchors] @ weighted.T


def als_scores(x, buyers, pool):
    if not x.nnz or not len(pool):
        return csr_matrix((len(buyers), x.shape[1]), dtype=np.float32)
    active = np.flatnonzero(np.diff(x.indptr))
    cols = np.unique(x.indices)
    model = AlternatingLeastSquares(factors=12, iterations=4, alpha=10,
                                    regularization=0.1, num_threads=1, random_state=42)
    model.fit(x[active][:, cols], show_progress=False)
    pool = pool[np.isin(pool, cols)]
    vectors = np.zeros((x.shape[0], 12), dtype=np.float32)
    vectors[active] = model.user_factors
    factors = model.item_factors[np.searchsorted(cols, pool)]
    scores = vectors[buyers] @ factors.T
    scores[scores <= 0] = 0
    result = csr_matrix(scores)
    return csr_matrix((result.data, pool[result.indices], result.indptr), shape=(len(buyers), x.shape[1]))


def retrieve(q, events, weights=None):
    cutoff = q.item(0, 'cutoff_us')
    user_ids, users = np.unique(events['user_id'].to_numpy(), return_inverse=True)
    ids, items = np.unique(events['item_id'].to_numpy(), return_inverse=True)
    users = users.astype(np.int32)
    items = items.astype(np.int32)
    times = events['ts'].to_numpy()
    kinds = events['kind'].to_numpy()
    shape = (len(user_ids), len(ids))
    buyers = np.searchsorted(user_ids, q['user_id'].to_numpy())
    anchors = np.searchsorted(ids, q['anchor_item_id'].to_numpy())
    unique, lookup = np.unique(anchors, return_inverse=True)
    index = np.full(len(ids), -1, np.int32)
    index[unique] = np.arange(len(unique))
    rows = np.arange(len(q))
    mask = kinds == 2
    blocked = csr_matrix((np.ones(mask.sum(), bool), (users[mask], items[mask])), shape=shape)[buyers]

    mask = kinds == 0
    pop = np.bincount(items[mask], weights=np.exp2((times[mask]-cutoff)/(3*DAY)), minlength=len(ids))
    pool = np.argsort(-pop, kind='stable')[:K + 1 + np.diff(blocked.indptr).max()]
    popularity = csr_matrix((pop[pool], pool, [0, len(pool)]), shape=(1, len(ids)))

    selected = np.full(len(user_ids), -1, np.int32)
    selected[buyers] = rows
    mask &= selected[users] >= 0
    pairs = selected[users[mask]].astype(np.int64) * len(ids) + items[mask]
    pair_ids, last = np.unique(pairs[::-1], return_index=True)
    strength = 1 / (1 + (cutoff - times[mask][::-1][last]) / DAY)
    personal = csr_matrix((strength, divmod(pair_ids, len(ids))), shape=(len(q), len(ids)))

    keep = recent_pairs(users, items, times, kinds, cutoff, len(ids))
    x = csr_matrix((np.ones(len(keep), np.float32), (users[keep], items[keep])), shape=shape)
    cosine, bm25 = collaborative(x, unique)
    r, c, data = transitions(users, items, times, kinds, index, cutoff)
    edges = csr_matrix((data, (r, c)), shape=(len(unique), 2 * len(ids)))
    active = np.flatnonzero(np.diff(x.tocsc().indptr))
    als_pool = active[np.argsort(-pop[active], kind='stable')[:1500]]
    als = als_scores(x, buyers, als_pool)

    matrices = [(personal, rows), (popularity, np.zeros_like(rows)), (cosine, lookup),
                (bm25, lookup), (edges[:, :len(ids)], lookup), (edges[:, len(ids):], lookup),
                (als, rows)]
    ranked = [rank_rows(m.indptr, m.indices, m.data, ix, blocked.indptr, blocked.indices,
                        anchors, len(ids)) for m, ix in matrices]
    ranks, scores = map(np.stack, zip(*ranked))
    merged = None if weights is None else fuse(ranks, scores, len(ids), weights)
    return ids, ranks, merged
