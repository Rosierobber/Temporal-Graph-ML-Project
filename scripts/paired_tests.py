import numpy as np
from scipy.stats import wilcoxon

def paired_bootstrap(a, b, B=10000, seed=0, chunk=250):
    """a, b: per-query reciprocal ranks of two methods on the SAME queries.
    Returns mean(a-b) and the 95% percentile CI from resampling queries."""
    assert a.shape == b.shape
    d = (a - b).astype(np.float64); n = len(d)
    rng = np.random.default_rng(seed)
    means = np.empty(B)
    for i in range(0, B, chunk):
        k = min(chunk, B - i)
        means[i:i + k] = d[rng.integers(0, n, size=(k, n))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)

def wilcoxon_p(a, b):
    d = a - b
    if not np.any(d != 0): return 1.0
    return float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
