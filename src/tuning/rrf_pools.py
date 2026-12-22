from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from src.evaluation.metrics import load_validation
from src.paths import SPLITS
from src.candidates.retrieval import retrieve, SOURCES
from src.candidates.source_data import requests_for, partition_events, batches


def collect_pool(split, output):
    requests = pl.read_parquet(split / 'requests.parquet') if isinstance(split, Path) else requests_for(split)
    cutoff = requests['cutoff_us'].max()
    day = requests.filter(pl.col('cutoff_us') == cutoff)
    _, targets = load_validation(SPLITS / split)
    queries = day.filter(pl.col('request_id').is_in(list(targets)))
    print(split, cutoff, len(queries), '/', len(day), flush=True)
    names = []
    lists = []
    with TemporaryDirectory() as folder, threadpool_limits(1, user_api='blas'):
        grouped, _ = partition_events(queries, folder)
        for i, (q, events) in enumerate(batches(grouped, folder)):
            ids, ranks, _ = retrieve(q, events)
            items = np.where(ranks >= 0, ids[ranks].astype(np.int64), 2**31)
            names.extend(q['request_id'].to_list())
            lists.append(items.transpose(1, 0, 2))
            if i % 200 == 0:
                print(split, len(names), flush=True)
    if len(set(names)) != queries.height:
        raise ValueError('Неполный набор запросов')
    np.savez_compressed(output, ids=np.asarray(names), pool=np.concatenate(lists),
                        total=day.height, cutoff=cutoff, sources=np.asarray(SOURCES))
