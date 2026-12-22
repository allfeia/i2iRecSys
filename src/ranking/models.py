import lightgbm as lgb
from catboost import CatBoostClassifier, CatBoostRanker, Pool

MODELS = ['Logloss', 'YetiRank', 'LambdaRank']
THREADS = 5


def fit(name, data, iterations=120, depth=6, learning_rate=0.075, l2=3.0):
    if name == 'LambdaRank':
        train = lgb.Dataset(data.x, label=data.y, group=data.sizes, feature_name=data.names)
        params = dict(objective='lambdarank', lambdarank_truncation_level=13,
                      max_depth=depth, num_leaves=min(63, 2 ** depth), learning_rate=learning_rate,
                      lambda_l2=l2, min_data_in_leaf=80, seed=42, deterministic=True,
                      force_col_wise=True, num_threads=THREADS, verbosity=-1)
        return lgb.train(params, train, num_boost_round=iterations)
    params = dict(iterations=iterations, depth=depth, learning_rate=learning_rate,
                  l2_leaf_reg=l2, random_seed=42, thread_count=THREADS,
                  allow_writing_files=False, verbose=False)
    if name == 'Logloss':
        model = CatBoostClassifier(loss_function='Logloss', **params)
        pool = Pool(data.x, label=data.y, feature_names=data.names)
    else:
        model = CatBoostRanker(loss_function='YetiRank:permutations=3', **params)
        pool = Pool(data.x, label=data.y, group_id=data.group, feature_names=data.names)
    return model.fit(pool)


def predict(model, x):
    if isinstance(model, lgb.Booster):
        return model.predict(x, num_threads=THREADS)
    if isinstance(model, CatBoostClassifier):
        return model.predict_proba(x, thread_count=THREADS)[:, 1]
    return model.predict(x, thread_count=THREADS)


def importance(model):
    if isinstance(model, lgb.Booster):
        values = model.feature_importance(importance_type='gain')
    else:
        values = model.get_feature_importance(type='PredictionValuesChange', thread_count=THREADS)
    return 100 * values / values.sum()


def load_model(name, path):
    if name == 'LambdaRank':
        return lgb.Booster(model_file=str(path))
    model = CatBoostClassifier() if name == 'Logloss' else CatBoostRanker()
    return model.load_model(str(path))
