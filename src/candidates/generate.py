import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from src.evaluation.metrics import hit_rate_at_k, ndcg_at_k, recall_at_k
from src.paths import CLEAN, EVALUATION, SPLITS, CANDIDATES, RRF
from src.candidates.retrieval import SOURCES, retrieve
from src.preprocessing.split import val_date
from src.candidates.source_data import batches, partition_events, requests_for

OUT = CANDIDATES


class Validation:
    def __init__(self, targets, catalog_size):
        self.catalog_size = catalog_size
        self.targets = dict(targets.group_by('request_id').agg('item_id').iter_rows())
        self.totals = {name: np.zeros(7) for name in (*SOURCES, 'rrf')}
        self.requests = 0

    def add(self, queries, ids, ranks, merged):
        self.requests += queries.height
        positives = [(i, self.targets[q]) for i, q in enumerate(queries['request_id'])
                     if q in self.targets]
        for name, items in zip(self.totals, [*ranks, merged]):
            row = self.totals[name]
            for i, relevant in positives:
                predicted = ids[items[i][items[i] >= 0]]
                row[0] += recall_at_k(predicted, relevant)
                row[1] += ndcg_at_k(predicted, relevant)
                row[2] += hit_rate_at_k(predicted, relevant)
            top = items[:, :10]
            row[3] += (top[:, 0] >= 0).sum()
            row[4] += (top[:, -1] >= 0).sum()
            row[5] += np.unique(top[top >= 0]).size
            row[6] += (items >= 0).sum()

    def report(self):
        rows = []
        for name, values in self.totals.items():
            n = self.requests
            m = len(self.targets)
            scores = dict(zip(['Recall@100','NDCG@10','HitRate@10'], values[:3] / m))
            rows.append(dict(model=name, requests=n, with_targets=m, **scores,
                             request_coverage=values[3] / n, full_list_share=values[4] / n,
                             catalog_coverage=values[5] / self.catalog_size,
                             mean_candidates=values[6] / n,
                             **{k + '_all': v * m / n for k, v in scores.items()}))
        return pl.DataFrame(rows)


def candidate_frame(q, ids, merged):
    indices, total, positions, scores = merged
    row, col = np.nonzero(indices >= 0)
    result = {
        'request_id': q['request_id'].gather(row),
        'item_id': ids[indices[row, col]],
        'rrf_rank': (col + 1).astype(np.uint8),
        'rrf_score': total[row, col],
        'source_count': (positions > 0).sum(axis=0, dtype=np.uint8)[row, col],
    }
    for i, name in enumerate(SOURCES):
        result[name + '_rank'] = positions[i, row, col]
        result[name + '_score'] = scores[i, row, col]
    return pl.DataFrame(result)


def complete_test(q, frame, history, catalog):
    counts = frame.group_by('request_id').len(name='n')
    short = q.join(counts, on='request_id', how='left').fill_null(0).filter(pl.col('n') < 10)
    if short.is_empty():
        return frame
    cat, region = short.select('microcat_id', 'region_id').row(0)
    cards = catalog.filter((pl.col('microcat_id') == cat) & (pl.col('region_id') == region))
    contacts = history.filter(
        (pl.col('event_type') == 'first_text_message') &
        pl.col('user_id').is_in(short['user_id'].to_list())
    ).select('user_id', 'item_id').collect(engine='streaming')
    pool = cards.select('item_id', 'location_id').collect(engine='streaming')
    anchor = pool.rename({'item_id': 'anchor_item_id', 'location_id': 'location'})
    extra = (
        short.join(anchor, on='anchor_item_id').join(pool, how='cross')
        .filter(pl.col('item_id') != pl.col('anchor_item_id'))
        .join(contacts, on=['user_id', 'item_id'], how='anti')
        .join(frame, on=['request_id', 'item_id'], how='anti')
        .with_columns((pl.col('location_id') != pl.col('location')).alias('other'))
        .sort('request_id', 'other', 'item_id')
        .with_columns((pl.col('n') + pl.col('item_id').cum_count().over('request_id')).alias('rrf_rank'))
        .filter(pl.col('rrf_rank') <= 10)
    )
    columns = [pl.col(c).cast(dtype) if c in extra.columns else pl.lit(0, dtype=dtype).alias(c)
               for c, dtype in frame.schema.items()]
    return pl.concat([frame, extra.select(columns)]).sort('request_id', 'rrf_rank')


def rrf_weights(mode, cutoff):
    if mode == 'equal':
        return np.ones(len(SOURCES))
    if mode != 'optuna':
        raise ValueError('Выберите equal или optuna')
    if cutoff < val_date:
        saved = pl.read_csv(RRF / 'rrf_train_weights.csv')
        if saved['trained_until_us'].max() > cutoff:
            raise ValueError('Веса подобраны на данных из будущего')
    else:
        saved = pl.read_csv(RRF / 'rrf_weights.csv')
    weights = dict(saved.select('source', 'optuna').iter_rows())
    return np.array([weights[name] for name in SOURCES])


def generate(queries, path, output, catalog_size, targets=None, mode='optuna'):
    weights = rrf_weights(mode, queries.item(0, "cutoff_us"))
    validation = Validation(targets, catalog_size) if targets is not None else None
    output.parent.mkdir(exist_ok=True, parents=True)
    tmp = output.with_suffix('.tmp')
    count, processed, buffer = 0, 0, []
    test = queries.item(0, 'cutoff_us') == 0
    if test:
        history = pl.scan_parquet(CLEAN / 'history_final.parquet').filter(pl.col('event_time_offset_us') < 0)
        catalog = pl.scan_parquet(CLEAN / 'catalog_final.parquet')
    writer = None
    try:
        for i, (q, events) in enumerate(batches(queries, path)):
            ids, ranks, merged = retrieve(q, events, weights)
            if validation is not None:
                validation.add(q, ids, ranks, merged[0])
            frame = candidate_frame(q, ids, merged)
            if test and (merged[0][:, 9] < 0).any():
                frame = complete_test(q, frame, history, catalog)
            processed += len(q)
            count += len(frame)
            buffer.append(frame)
            if writer is None:
                writer = pq.ParquetWriter(tmp, frame.to_arrow().schema, compression='zstd')
            if count >= 200_000:
                writer.write_table(pl.concat(buffer).to_arrow())
                count, buffer = 0, []
            if i % 500 == 0:
                print(output.stem, processed, '/', len(queries), flush=True)
        if buffer:
            writer.write_table(pl.concat(buffer).to_arrow())
    finally:
        if writer is not None:
            writer.close()
    if processed != len(queries):
        raise ValueError('Число обработанных запросов не совпало')
    tmp.replace(output)
    if validation is not None:
        report = validation.report()
        EVALUATION.mkdir(parents=True, exist_ok=True)
        filename = 'candidates.csv' if mode == 'optuna' else 'candidates_equal.csv'
        report.write_csv(EVALUATION / filename)
        print(report.select('model','Recall@100','NDCG@10','request_coverage','mean_candidates'))


def save_short_requests(queries, path):
    counts = (
        pl.scan_parquet(path)
        .group_by('request_id')
        .len(name='candidates')
        .collect(engine='streaming')
    )
    short = (
        queries.select('request_id')
        .join(counts, on='request_id', how='left')
        .fill_null(0)
        .filter(pl.col('candidates') < 10)
        .sort('candidates', 'request_id')
    )
    short.write_csv(path.with_suffix('.short.csv'))
    print('Меньше 10 кандидатов:', short.height, 'без кандидатов:', short.filter(pl.col('candidates') == 0).height)


def run(split, mode='optuna'):
    queries = requests_for(split)
    targets = pl.read_parquet(SPLITS / 'val/targets.parquet') if split == 'val' else None
    for group in queries.sort('cutoff_us').partition_by('cutoff_us'):
        cutoff = group.item(0, 'cutoff_us')
        folder = OUT if mode == 'optuna' else OUT / 'equal'
        output = folder / split / f'candidates_{cutoff}.parquet'
        with TemporaryDirectory() as path:
            group, size = partition_events(group, path)
            generate(group, path, output, size, targets, mode)
        save_short_requests(group, output)
        print(output, pq.read_metadata(output).num_rows, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('split', choices=['val', 'train', 'test', 'all'], default='val', nargs='?')
    parser.add_argument('--rrf', choices=['equal', 'optuna'], default='optuna')
    args = parser.parse_args()
    part = args.split
    start = perf_counter()
    with threadpool_limits(limits=1, user_api='blas'):
        for split in (['val', 'train', 'test'] if part == 'all' else [part]):
            run(split, args.rrf)
    print('Время, с:', round(perf_counter() - start, 1))
