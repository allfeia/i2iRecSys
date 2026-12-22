import shutil

import duckdb
import polars as pl

from src.paths import ROOT, RAW, CLEAN, SPLITS


def connect_db():
    return duckdb.connect(config={
        'threads': 2,
        'memory_limit': '2GB',
        'temp_directory': str(ROOT / 'data/tmp'),
        'preserve_insertion_order': False
    })


def current(source, dest):
    return dest.is_file() and dest.stat().st_mtime_ns >= source.stat().st_mtime_ns


def deduplicate():
    CLEAN.mkdir(parents=True, exist_ok=True)
    raw = RAW / 'history.parquet'
    clean = CLEAN / 'history_clean.parquet'
    if not current(raw, clean):
        tmp = clean.with_suffix('.tmp.parquet')
        with connect_db() as db:
            events = db.read_parquet(str(raw))
            events.distinct().write_parquet(str(tmp), compression='zstd', overwrite=True)
        tmp.replace(clean)
    return clean


def fill_region(source, dest):
    if current(source, dest):
        return
    rows = pl.scan_parquet(source)
    region = pl.col('region_id')
    if rows.select((region == -1).any()).collect().item():
        raise ValueError(f'В {source.name} код -1 уже занят')
    tmp = dest.with_suffix('.tmp.parquet')
    rows.with_columns(region.fill_null(-1)).sink_parquet(tmp)
    tmp.replace(dest)


def prepare():
    for name in ['catalog', 'history', 'requests']:
        if not (RAW / f'{name}.parquet').is_file():
            raise FileNotFoundError(f'Положите {name}.parquet в {RAW}')
    history = deduplicate()
    fill_region(RAW / 'catalog.parquet', CLEAN / 'catalog_final.parquet')
    fill_region(history, CLEAN / 'history_final.parquet')
    # В тестовой части только запросы. Будущих сообщений для них нет.
    test = SPLITS / 'test'
    test.mkdir(parents=True, exist_ok=True)
    for name in ['requests.parquet', 'requests_extra.parquet']:
        if name == 'requests_extra.parquet' and not (RAW / name).is_file():
            continue
        tmp = test / (name + '.tmp')
        shutil.copyfile(RAW / name, tmp)
        tmp.replace(test / name)


if __name__ == '__main__':
    prepare()
