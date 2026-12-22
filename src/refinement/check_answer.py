import sys
from pathlib import Path

import polars as pl

from src.paths import CLEAN, RAW


def check(path, source=None):
    if source is None:
        source = RAW / ('requests_extra.parquet' if Path(path).name == 'answer_extra.csv' else 'requests.parquet')
    answer = pl.read_csv(path, schema_overrides={'item_ids': pl.String})
    queries = pl.read_parquet(source)
    if answer.columns != ['request_id', 'item_ids'] or not answer['request_id'].equals(queries['request_id']):
        raise ValueError('Проверьте заголовок и порядок запросов')

    cards = pl.read_parquet(CLEAN / 'catalog_final.parquet', columns=['item_id', 'microcat_id', 'region_id'])
    lists = answer.select('request_id', pl.col('item_ids').str.split(' ').alias('item_id'))
    sizes = lists.select('request_id', pl.col('item_id').list.len().fill_null(0).alias('size'))
    rows = (lists.drop_nulls('item_id').explode('item_id')
            .with_columns(pl.col('item_id').cast(cards.schema['item_id']))
            .join(queries, on='request_id'))
    if rows.select('request_id', 'item_id').is_duplicated().any() or (sizes['size'] > 10).any():
        raise ValueError('Повторы или превышен лимит')

    allowed = (rows.filter(pl.col('item_id') != pl.col('anchor_item_id'))
               .join(cards, left_on='anchor_item_id', right_on='item_id')
               .join(cards, on=['item_id', 'microcat_id', 'region_id'], how='semi'))
    messages = (pl.scan_parquet(CLEAN / 'history_final.parquet')
                .filter((pl.col('event_type') == 'first_text_message') & (pl.col('event_time_offset_us') < 0))
                .select('user_id', 'item_id').collect(engine='streaming'))
    if allowed.height != rows.height or rows.join(messages, on=['user_id', 'item_id'], how='semi').height:
        raise ValueError('Недопустимые объявления')

    short = sizes.filter(pl.col('size') < 10)
    if not short.is_empty():
        missing = (short.join(queries, on='request_id')
                   .join(cards, left_on='anchor_item_id', right_on='item_id')
                   .join(cards, on=['microcat_id', 'region_id'])
                   .filter(pl.col('item_id') != pl.col('anchor_item_id'))
                   .join(messages, on=['user_id', 'item_id'], how='anti')
                   .join(rows, on=['request_id', 'item_id'], how='anti'))
        if not missing.is_empty():
            raise ValueError('В короткой выдаче пропущены доступные объявления')
    print(answer.height, rows.height, sizes.group_by('size').len(name='requests').sort('size'))


if __name__ == '__main__':
    check(Path(sys.argv[1]))
