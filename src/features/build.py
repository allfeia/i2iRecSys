import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import polars as pl
import pyarrow.parquet as pq

from src.paths import CANDIDATES, FEATURES, FEATURE_REPORTS
from src.candidates.retrieval import SOURCES
from src.candidates.combine import combine, step_for
from .context import stage_inputs, parts, labels_for
from .signals import build_features

KEYS = ['request_id', 'item_id']
EXCLUDE = [*KEYS, 'cutoff_us', 'target']


def feature_columns(frame):
    return [name for name in frame.columns if name not in EXCLUDE]


def with_target(frame, labels):
    if labels is None:
        return frame
    return frame.join(labels, on=KEYS, how='left', validate='m:1').with_columns(pl.col('target').fill_null(0))


def validate(frame):
    if frame.null_count().sum_horizontal().item():
        raise ValueError('Пропуски в данных')
    floats = [k for k, dtype in frame.schema.items() if dtype.is_float()]
    if not frame.select(pl.all_horizontal(pl.col(floats).is_finite()).all()).item():
        raise ValueError('Обнаружены неконечные значения')
    if frame['ii_cosine_7d'].max() > 1.00001 or frame['item_conversion_7d'].max() > 1:
        raise ValueError('Недопустимый диапазон признаков')
    if not frame.select((pl.sum_horizontal([(pl.col(s + '_rank') > 0).cast(pl.UInt8)
                                             for s in (*SOURCES, 'profile')]) == pl.col('source_count')).all()).item():
        raise ValueError('Неверное количество источников')


def save_features(split, cutoff, source, tmp, queries, cards, dest):
    step = step_for(cutoff)
    labels = labels_for(split, queries)
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix('.tmp')
    n_rows = n_queries = positives = hits = 0
    writer = None
    try:
        for i, (q, catalog, events, pairs) in enumerate(parts(queries, cards, tmp)):
            if events['ts'].max() >= cutoff or q['anchor_view_offset_us'].max() >= cutoff:
                raise ValueError('Событие за границей отсечения')
            pairs = combine(q, catalog, events, pairs, step)
            frame = build_features(q, catalog, events, pairs, cutoff)
            frame = with_target(frame, labels).sort('request_id', 'candidate_rank')
            validate(frame)
            if labels is not None:
                positives += frame['target'].sum()
                hits += frame.filter(pl.col('target') == 1)['request_id'].n_unique()
            n_rows += frame.height
            n_queries += frame['request_id'].n_unique()
            if writer is None:
                writer = pq.ParquetWriter(partial, frame.to_arrow().schema, compression='zstd')
            writer.write_table(frame.to_arrow(), row_group_size=125_000)
            if (i + 1) % 12 == 0:
                print(split, cutoff, 'Обработано строк:', n_rows, flush=True)
            del frame
    finally:
        if writer is not None:
            writer.close()
    if n_rows < pq.read_metadata(source).num_rows or n_rows != pq.read_metadata(partial).num_rows:
        raise ValueError('Не совпадает количество строк')
    partial.replace(dest)
    return dict(split=split, cutoff_us=cutoff, rows=n_rows, queries=n_queries,
                without_candidates=queries.height - n_queries,
                total_targets=labels.height if labels is not None else None,
                positive_pairs=positives if labels is not None else None,
                positive_queries=hits if labels is not None else None)


def merge_train(files, dest):
    partial = dest.with_suffix('.tmp')
    expected = sum(pq.read_metadata(path).num_rows for path in files)
    pl.scan_parquet(files).sink_parquet(partial, compression='zstd', row_group_size=125_000)
    if pq.read_metadata(partial).num_rows != expected:
        raise ValueError('Не совпадает количество строк в train')
    partial.replace(dest)


def run(split):
    files = sorted((CANDIDATES / split).glob('candidates_*.parquet'), key=lambda p: int(p.stem.split('_')[-1]))
    if not files:
        raise FileNotFoundError(CANDIDATES / split)
    if split != 'train' and len(files) != 1:
        raise ValueError(f'Для {split} ожидается один срез кандидатов')
    result = []
    output = FEATURES / split
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as folder:
        final = output / f'{split}.parquet'
        tables = []
        for source in files:
            cutoff = int(source.stem.split('_')[-1])
            dest = Path(folder) / f'{cutoff}.parquet' if split == 'train' else final
            with TemporaryDirectory() as scratch:
                tmp = Path(scratch)
                queries, cards = stage_inputs(split, cutoff, source, tmp)
                result.append(save_features(split, cutoff, source, tmp, queries, cards, dest))
                tables.append(dest)
                print(result[-1], flush=True)
                del queries, cards
        if split == 'train':
            merge_train(tables, final)
    FEATURE_REPORTS.mkdir(exist_ok=True, parents=True)
    pl.DataFrame(result).sort('cutoff_us').write_csv(FEATURE_REPORTS / f'{split}.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('split', choices=['train', 'val', 'test', 'all'], default='all', nargs='?')
    start = perf_counter()
    args = parser.parse_args()
    for name in (['train', 'val', 'test'] if args.split == 'all' else [args.split]):
        run(name)
    print('Время, с:', round(perf_counter() - start, 1))
