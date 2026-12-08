import pandas as pd
import numpy as np
from sklearn.feature_selection import mutual_info_regression
from scipy.stats import spearmanr


def pearson_correlation(x: pd.Series, y: pd.Series) -> float:
    return abs(float(x.corr(y)))


def spearman_correlation(x: pd.Series, y: pd.Series) -> float:
    """Non-linear monotonic correlation (Spearman rank correlation)."""
    val = spearmanr(x, y).statistic
    return abs(float(val))

def subsampled_mutual_information(x: pd.Series, y: pd.Series, n_samples: int = 300) -> float:
    """Fast estimation of Mutual Information using stratified subsampling."""
    if len(x) > n_samples:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(x), size=n_samples, replace=False)
        xv = x.iloc[idx].values.reshape(-1, 1)
        yv = y.iloc[idx].values
    else:
        xv = x.values.reshape(-1, 1)
        yv = y.values
    return float(mutual_info_regression(xv, yv, n_neighbors=3, random_state=42)[0])
