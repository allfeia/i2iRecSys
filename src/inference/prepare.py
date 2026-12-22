from pathlib import Path
from tempfile import TemporaryDirectory

from threadpoolctl import threadpool_limits

from src.candidates.generate import generate
from src.candidates.source_data import partition_events, requests_for
from src.features.build import save_features
from src.features.context import stage_inputs
from src.paths import ROOT

DATA = ROOT / 'data/submission'


def prepare():
    DATA.mkdir(parents=True, exist_ok=True)
    source = DATA / 'candidates.parquet'
    dest = DATA / 'features.parquet'
    queries = requests_for('test', main_only=True)
    with TemporaryDirectory() as folder, threadpool_limits(1, user_api='blas'):
        grouped, size = partition_events(queries, folder)
        generate(grouped, folder, source, size)
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        queries, cards = stage_inputs('test', 0, source, tmp, main_only=True)
        print(save_features('test', 0, source, tmp, queries, cards, dest))


if __name__ == '__main__':
    prepare()
