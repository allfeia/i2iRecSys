from .network import OUT, ROOT
from .train import validate, refit
from .predict import submit


if __name__ == '__main__':
    models = ROOT / 'models/network'
    validate(OUT, ROOT / 'results/network')
    refit(OUT, models)
    submit(OUT, models, ROOT / 'answer_v3.csv')
