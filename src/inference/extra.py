from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from src.paths import ROOT, CLEAN, RAW, FEATURES
from src.refinement import behavior, network, expand, neighbors, intent
from src.refinement.check_answer import check
from src.refinement.finalize import rank
from src.refinement.last import model_paths

BATCH_SIZE = 20000
EXTRA = RAW / 'requests_extra.parquet'
Q = 'request_id'
GROUP = ['microcat_id', 'region_id']


def partition(folder, queries):
    source = FEATURES / 'test/test.parquet'
    batches = queries.select(Q, 'batch').lazy()
    pairs = pl.scan_parquet(source).join(batches, on=Q, how='inner')
    pairs.sink_parquet(pl.PartitionByKey(folder, by='batch', include_key=False),
                       compression='lz4', mkdir=True)


def predict_batch(frame, queries):
    active = queries.join(frame.select(Q).unique(), on=Q, how='semi')
    if active.is_empty():
        return queries.select(Q, pl.lit(None, dtype=pl.String).alias('item_ids'))
    frame = behavior.enrich(frame, 'test', active)
    frame = network.transform(0, frame, active)
    frame = expand.transform(0, frame, active)
    frame = neighbors.transform(0, frame, active)
    frame = intent.transform(0, frame, active)
    return rank(frame, model_paths())


def generate(folder):
    requests = pl.read_parquet(EXTRA)
    main = pl.read_csv(ROOT / 'answer.csv', schema_overrides={'item_ids': pl.String})
    original = pl.read_parquet(RAW / 'requests.parquet')
    if not main[Q].equals(original[Q]) or original.join(requests, on=original.columns, how='anti').height:
        raise ValueError('Проверьте основной ответ и пересечение запросов')
    if requests[Q].n_unique() != requests.height:
        raise ValueError('Повторы request_id')
    cards = pl.read_parquet(CLEAN / 'catalog_final.parquet', columns=['item_id', *GROUP])
    queries = (requests.join(main, on=Q, how='anti')
               .join(cards, left_on='anchor_item_id', right_on='item_id')
               .select(Q, 'user_id', *GROUP, 'anchor_item_id')
               .sort(*GROUP, Q).with_row_index('idx')
               .with_columns((pl.col('idx') // BATCH_SIZE).alias('batch')).drop('idx'))
    del cards
    if queries.height + main.height != requests.height:
        raise ValueError('Не найдены опорные карточки')
    partition(folder, queries)
    answers = [main]
    for index, batch in enumerate(queries.iter_slices(BATCH_SIZE)):
        print('Пакет', index + 1, 'из', queries['batch'].max() + 1, flush=True)
        directory = folder / f'batch={index}'
        if not directory.is_dir():
            raise ValueError('Нет кандидатов для целого пакета. Пересоберите признаки по requests_extra.parquet.')
        frame = pl.read_parquet(directory / '*.parquet', hive_partitioning=False)
        top = predict_batch(frame, batch.drop('batch'))
        answers.append(top)
        del frame
        print('Готово запросов', main.height + min((index + 1) * BATCH_SIZE, queries.height), flush=True)
    return requests.select(Q).join(pl.concat(answers), on=Q, how='left', maintain_order='left', validate='1:1')


def run():
    with TemporaryDirectory(dir=ROOT / 'data') as tmp:
        folder = Path(tmp)
        answer = generate(folder)
        output = folder / 'answer_extra.csv'
        answer.write_csv(output, quote_style='never')
        check(output, EXTRA)
        output.replace(ROOT / 'answer_extra.csv')


if __name__ == '__main__':
    run()
