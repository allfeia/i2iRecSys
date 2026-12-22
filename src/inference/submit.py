import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from src.paths import ROOT
from src.refinement.finalize import forecast
from src.refinement.intent import INTENT
from src.refinement.last import ensemble, model_paths, validate


def submit(output, train=False):
    if train:
        for path, model in ensemble([4, 3, 2, 1]):
            path.parent.mkdir(parents=True, exist_ok=True)
            model.save_model(str(path))
            print('Обучена модель', path.relative_to(ROOT), flush=True)

    paths = model_paths()
    for path in [INTENT / 'day0.parquet', *paths]:
        if not path.is_file():
            raise FileNotFoundError(f'Нет файла {path}. Проверьте шаги подготовки и обучения в README.')

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        temp = Path(folder) / 'answer.csv'
        forecast(folder=INTENT, path=temp, paths=paths)
        if output.exists():
            if temp.read_bytes() != output.read_bytes():
                raise FileExistsError(f'{output} отличается от прогноза. Укажите другой путь через --output.')
            print('Прогноз полностью совпал с', output)
        else:
            temp.replace(output)
            print('Сохранен', output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Собираем и проверяем файл рекомендаций.')
    parser.add_argument('--train', action='store_true', help='Переобучить модели перед прогнозом')
    parser.add_argument('--validate', action='store_true', help='Посчитать метрики V8 на днях 27 и 28')
    parser.add_argument('--output', type=Path, default=ROOT / 'answer.csv')
    args = parser.parse_args()
    submit(args.output, args.train)
    if args.validate:
        validate()
