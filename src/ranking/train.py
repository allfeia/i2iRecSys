import json
from time import perf_counter

import optuna
import polars as pl

from .data import Groups, read_pairs, targets
from .models import MODELS, fit, predict, importance, load_model
from src.paths import ROOT
from src.preprocessing.split import train_dates


def experiment(name, train, valid, truth, params):
    start = perf_counter()
    model = fit(name, train, **params)
    metrics = valid.evaluate(predict(model, valid.x), truth)
    print(name, params, metrics, round(perf_counter() - start, 1), 'с', flush=True)
    return model, metrics


def tune(frame, output, trials=8):
    cutoff = max(train_dates)
    earlier = Groups(frame.filter(pl.col('cutoff_us') < cutoff))
    latest = Groups(frame.filter(pl.col('cutoff_us') == cutoff))
    truth = targets('train', cutoff)
    scores = []
    for name in MODELS:
        _, metrics = experiment(name, earlier, latest, truth, {})
        scores.append(dict(model=name, **metrics))
    pl.DataFrame(scores).write_csv(output / 'inner.csv')
    leader = max(scores, key=lambda row: row['NDCG@10'])['model']

    def objective(trial):
        params = dict(iterations=trial.suggest_int('iterations', 80, 240, step=40),
                      depth=trial.suggest_int('depth', 4, 8),
                      learning_rate=trial.suggest_float('learning_rate', 0.035, 0.15, log=True),
                      l2=trial.suggest_float('l2', 1, 15, log=True))
        _, result = experiment(leader, earlier, latest, truth, params)
        return result['NDCG@10']

    sampler = optuna.samplers.TPESampler(seed=42, n_startup_trials=4)
    study = optuna.create_study(direction='maximize', sampler=sampler)
    study.optimize(objective, n_trials=trials)
    study.trials_dataframe(attrs=('number', 'params', 'value')).to_csv(output / 'trials.csv', index=False)
    config = dict(model=leader, params=study.best_params)
    (output / 'tuned.json').write_text(json.dumps(config, indent=2))
    return config


def compare(frame, validation, config, output, models):
    train = Groups(frame)
    valid = Groups(validation)
    truth = targets('val')
    if train.names != valid.names:
        raise ValueError('Признаки train и val различаются')
    baseline = valid.evaluate(-validation['candidate_rank'].to_numpy().astype(float), truth)
    scores = [dict(model='RRF + UserCF', **baseline)]
    baseline_params = dict(iterations=120, depth=6, learning_rate=0.075, l2=3.0)
    options = [(name, name, baseline_params) for name in MODELS]
    options.append((config['model'] + '_optuna', config['model'], config['params']))
    previous = json.loads((ROOT / 'results/previous/ranking/tuned.json').read_text())
    if previous != config:
        options.append(('LambdaRank_previous_params', previous['model'], previous['params']))
    best = None
    for label, name, params in options:
        model, metrics = experiment(name, train, valid, truth, params)
        row = dict(model=label, **metrics)
        scores.append(row)
        if best is None or row['NDCG@10'] > best['NDCG@10']:
            best = row
            winner = model
            algorithm = name
            settings = params
    results = pl.DataFrame(scores).sort('NDCG@10', descending=True)
    results.write_csv(output / 'comparison.csv')
    print(results)
    models.mkdir(parents=True, exist_ok=True)
    filename = 'best.txt' if algorithm == 'LambdaRank' else 'best.cbm'
    winner.save_model(str(models / filename))
    metadata = dict(algorithm=algorithm, file=filename, params=settings, features=train.names, **best)
    (models / 'best.json').write_text(json.dumps(metadata, indent=2))
    values = importance(winner)
    pl.DataFrame({'feature': train.names, 'importance_pct': values}).sort(
        'importance_pct', descending=True
    ).write_csv(output / 'importance.csv')
    restored = load_model(algorithm, models / filename)
    check = valid.evaluate(predict(restored, valid.x), truth)
    if check['NDCG@10'] != best['NDCG@10']:
        raise ValueError('Оценка после загрузки модели изменилась')


if __name__ == '__main__':
    output = ROOT / 'results/ranking'
    output.mkdir(parents=True, exist_ok=True)
    train = read_pairs('train')
    config = tune(train, output)
    compare(train, read_pairs('val'), config, output, ROOT / 'models/ranking')
