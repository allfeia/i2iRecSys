import polars as pl
from src.paths import ROOT, SPLITS, FEATURES
from .behavior import enrich

DATA = ROOT / 'data/refinement'


def sample(split):
    if split == 'test':
        return pl.read_parquet(ROOT / 'data/submission/features.parquet')
    labels = pl.read_parquet(SPLITS / split / 'targets.parquet')
    ids = labels.select('request_id').unique()
    return (pl.scan_parquet(FEATURES / split / f'{split}.parquet')
            .join(ids.lazy(), on='request_id', how='semi').collect(engine='streaming')
            .sort('request_id', 'candidate_rank'))


def build(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for split in ['train', 'val', 'test']:
        for day in sample(split).partition_by('cutoff_us'):
            cutoff = day['cutoff_us'][0]
            frame = enrich(day, split)
            if frame.height != day.height:
                raise ValueError('Изменилось число кандидатов')
            frame.write_parquet(folder / f'day{cutoff}.parquet')
            print(split, cutoff, frame.shape, flush=True)
            del frame


if __name__ == '__main__':
    build(DATA)
