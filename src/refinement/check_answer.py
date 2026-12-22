from pathlib import Path
import sys
import polars as pl
from .behavior import RAW, CLEAN, I, U, Q, M, T


def check(path):
    answer = pl.read_csv(path)
    queries = pl.read_parquet(RAW / 'requests.parquet')
    if answer.columns != [Q,'item_ids'] or not answer[Q].equals(queries[Q]):
        raise ValueError('Проверьте заголовок и порядок запросов')
    cards = pl.read_parquet(CLEAN / 'catalog_final.parquet').select(I,'microcat_id','region_id')
    rows = (answer.with_columns(pl.col('item_ids').str.split(' ').alias(I))
            .explode(I).select(Q,pl.col(I).cast(pl.Int32)).join(queries,on=Q))
    if rows.select(Q,I).is_duplicated().any() or rows.group_by(Q).len()['len'].max()>10:
        raise ValueError('Повторы или превышен лимит')
    allowed = (rows.filter(pl.col(I)!=pl.col('anchor_item_id'))
               .join(cards,left_on='anchor_item_id',right_on=I)
               .join(cards,on=[I,'microcat_id','region_id'],how='semi'))
    messages = (pl.scan_parquet(CLEAN / 'history_final.parquet').filter(M & (T<0))
                .select(U,I).collect(engine='streaming'))
    if allowed.height!=rows.height or rows.join(messages,on=[U,I],how='semi').height:
        raise ValueError('Недопустимые объявления')
    print(answer.height,rows.height,rows.group_by(Q).len().group_by('len').len(name='requests'))


if __name__ == '__main__':
    check(Path(sys.argv[1]))
