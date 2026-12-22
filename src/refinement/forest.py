import lightgbm as lgb


def fit_forest(data):
    train = lgb.Dataset(data.x, label=data.y, group=data.sizes, feature_name=data.names)
    for seed, depth, cut in [(42,5,10),(43,6,13),(44,7,16)]:
        params = dict(objective='lambdarank', lambdarank_truncation_level=cut,
                      max_depth=depth, num_leaves=40, learning_rate=0.055,
                      feature_fraction=0.75, lambda_l2=5, min_data_in_leaf=150,
                      seed=seed, deterministic=True, force_col_wise=True, num_threads=5, verbosity=-1)
        yield lgb.train(params, train, num_boost_round=155)
