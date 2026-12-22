import json

import polars as pl

from src.paths import ROOT
from src.preprocessing.split import DAY, train_dates, val_date
from src.ranking.data import Groups, read_pairs
from src.ranking.models import fit

FINAL = ROOT / 'models/final'


def refit():
    chosen = json.loads((ROOT / 'models/ranking/best.json').read_text())
    validation = read_pairs('val')
    validation = validation.filter(pl.col('target').max().over('request_id') == 1)
    frame = pl.concat([read_pairs('train'), validation]).sort('request_id', 'candidate_rank')
    dates = sorted(frame['cutoff_us'].unique().to_list())
    if dates != sorted([*train_dates, val_date]) or dates[-1] + DAY > 0:
        raise ValueError('Проверьте даты обучающих срезов')
    groups = Groups(frame)
    if groups.names != chosen['features']:
        raise ValueError('Изменились признаки')
    model = fit(chosen['algorithm'], groups, **chosen['params'])
    FINAL.mkdir(parents=True, exist_ok=True)
    name = 'ranker.txt' if chosen['algorithm'] == 'LambdaRank' else 'ranker.cbm'
    model.save_model(str(FINAL / name))
    summary = dict(file=name, algorithm=chosen['algorithm'], params=chosen['params'],
                   cutoffs=dates, queries=len(groups.ids), pairs=len(frame),
                   positives=int(groups.y.sum()), features=groups.names)
    (FINAL / 'ranker.json').write_text(json.dumps(summary, indent=2))
    print('Запросов:', len(groups.ids), 'Пар:', len(frame), 'Положительных:', groups.y.sum())


if __name__ == '__main__':
    refit()
