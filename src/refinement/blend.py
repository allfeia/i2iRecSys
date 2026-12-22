from .weighted import BASE, MODELS, train, forecast, INTENT, ROOT


def build():
    MODELS.mkdir(exist_ok=True,parents=True)
    paths = [BASE/f'{i}.txt' for i in [0,1]]
    for index in [0,1]:
        path = MODELS/f'{index}.txt'
        model = train([4,3,2,1],index)
        model.save_model(str(path))
        paths.append(path)
    forecast(INTENT,MODELS,ROOT/'answer_v7.csv',140,paths)


if __name__ == '__main__':
    build()
