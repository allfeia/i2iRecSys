import numpy as np
import polars as pl

from src.paths import ROOT
from src.preprocessing.split import DAY
from .build import DATA


def read(folder, days):
    return pl.read_parquet([folder / f'day{-d*DAY}.parquet' for d in days])


def scale(scores, group, sizes):
    means = np.bincount(group, weights=scores) / sizes
    centered = scores - means[group]
    std = np.sqrt(np.bincount(group, weights=centered ** 2) / sizes)
    return centered / np.maximum(std[group], 1e-6)
