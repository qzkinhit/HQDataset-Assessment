"""Finite-population error-rate intervals from an audit without replacement.

Detector flags partition the dataset into strata prior to sampling, and audited
items within each stratum are drawn by simple random sampling without replacement. Each stratum's unknown
error count is bounded by equal-tailed hypergeometric inversion with Bonferroni
adjustment across nonempty strata, yielding simultaneous coverage of at least
``confidence`` for the overall dataset error rate.
"""

from dataclasses import dataclass
from functools import lru_cache
import math
import operator
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.stats import hypergeom


METHOD = "finite_population_hypergeometric_bonferroni_v1"


def _count(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("{} must be a nonnegative integer, not bool".format(name))
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise ValueError("{} must be a nonnegative integer".format(name)) from exc
    if result < 0:
        raise ValueError("{} must be nonnegative".format(name))
    return int(result)


def _confidence(value):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("confidence must lie strictly between zero and one")
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("confidence must be a finite number") from exc
    if not math.isfinite(value) or not 0.0 < value < 1.0:
        raise ValueError("confidence must lie strictly between zero and one")
    return value


@lru_cache(maxsize=262144)
def _invert_count(k, n, population, tail_alpha):
    if n == 0:
        return 0, population
    if n == population:
        return k, k
    first, last = k, population - n + k
    left, right = first, last
    while left < right:
        middle = (left + right) // 2
        if hypergeom.sf(k - 1, population, middle, n) >= tail_alpha:
            right = middle
        else:
            left = middle + 1
    low = left
    left, right = first, last
    while left < right:
        middle = (left + right + 1) // 2
        if hypergeom.cdf(k, population, middle, n) >= tail_alpha:
            left = middle
        else:
            right = middle - 1
    return low, left


def hypergeometric_count_interval(k: int, n: int, population: int,
                                  confidence: float = 0.95) -> Tuple[int, int]:
    """Bound the unknown number of errors among ``population`` fixed items.

    ``k`` errors are observed in a uniform sample of ``n`` distinct items.
    Both endpoints are inclusive integers.  No sample returns [0, population]
    and a census returns [k, k].  The calculation uses scipy's hypergeometric
    cdf/sf and monotone integer bisection; repeated inputs are cached.
    """
    k, n = _count(k, "k"), _count(n, "n")
    population = _count(population, "population")
    confidence = _confidence(confidence)
    if k > n or n > population:
        raise ValueError("counts must satisfy 0 <= k <= n <= population")
    return _invert_count(k, n, population, (1.0 - confidence) / 2.0)


@dataclass(frozen=True)
class FinitePopulationRate:
    estimate: Optional[float]
    low: float
    high: float
    confidence: float
    method: str
    population_sizes: Tuple[int, ...]
    sample_sizes: Tuple[int, ...]
    error_counts: Tuple[int, ...]
    count_intervals: Tuple[Tuple[int, int], ...]
    unsampled_strata: Tuple[int, ...]
    estimate_reason: str


def stratified_error_interval(error_counts: Sequence[int],
                              sample_sizes: Sequence[int],
                              population_sizes: Sequence[int],
                              confidence: float = 0.95) -> FinitePopulationRate:
    """Estimate a dataset's error fraction and bound it under stratified sampling.

    An unsampled nonempty stratum contributes [0, N_h] to the error-count bound,
    and the point estimate falls back to the pooled sample fraction. With an
    empty audit, the point estimate is None and the interval is [0, 1].
    """
    counts = tuple(_count(x, "error count") for x in error_counts)
    samples = tuple(_count(x, "sample size") for x in sample_sizes)
    populations = tuple(_count(x, "population size") for x in population_sizes)
    confidence = _confidence(confidence)
    if not counts or not len(counts) == len(samples) == len(populations):
        raise ValueError("the three nonempty sequences must have equal lengths")
    if any(k > n or n > size for k, n, size in zip(counts, samples, populations)):
        raise ValueError("each stratum must satisfy 0 <= k_h <= n_h <= N_h")
    total = sum(populations)
    if total == 0:
        raise ValueError("the total population must be nonempty")
    active = sum(size > 0 for size in populations)
    tail_alpha = (1.0 - confidence) / (2.0 * active)
    intervals = tuple(_invert_count(k, n, size, tail_alpha)
                      for k, n, size in zip(counts, samples, populations))
    unsampled = tuple(i for i, (n, size) in enumerate(zip(samples, populations))
                      if size > 0 and n == 0)
    if sum(samples) == 0:
        estimate, reason = None, "no_audit"
    elif unsampled:
        estimate = sum(counts) / sum(samples)
        reason = "pooled_sample_fallback_unsampled_population_stratum"
    else:
        estimate = sum((size / total) * (k / n)
                       for k, n, size in zip(counts, samples, populations) if size)
        reason = "population_weighted_stratum_proportions"
    return FinitePopulationRate(
        estimate, sum(a for a, _ in intervals) / total,
        sum(b for _, b in intervals) / total, confidence, METHOD,
        populations, samples, counts, intervals, unsampled, reason)


def detector_interval_from_counts(tp: int, fn: int, fp: int, tn: int,
                                 population_positive: int,
                                 population_negative: int,
                                 confidence: float = 0.95) -> FinitePopulationRate:
    """Two detector strata: flagged (tp, fp) and unflagged (fn, tn).

    Confusion counts contain only audited items.  The two population counts
    come from scanning detector flags on the full dataset, without its truth.
    """
    tp, fn, fp, tn = (_count(x, name) for x, name in
                      ((tp, "tp"), (fn, "fn"), (fp, "fp"), (tn, "tn")))
    return stratified_error_interval((tp, fn), (tp + fp, fn + tn),
                                     (population_positive, population_negative),
                                     confidence)


def _binary_vector(values, name):
    values = np.asarray(values)
    if values.ndim != 1 or not np.isin(values, [0, 1]).all():
        raise ValueError("{} must be a one-dimensional binary array".format(name))
    return values.astype(bool)


def calibrate_from_audit(flags, audit_index, audit_truth,
                         confidence: float = 0.95) -> FinitePopulationRate:
    """Compute a finite-population interval from full detector flags and audited indices."""
    flags = _binary_vector(flags, "flags")
    truth = _binary_vector(audit_truth, "audit_truth")
    index = np.asarray(audit_index)
    if index.ndim != 1 or len(index) != len(truth):
        raise ValueError("audit_index and audit_truth must be equally long vectors")
    index = np.asarray([_count(x, "audit index") for x in index], dtype=np.int64)
    if len(index) != len(np.unique(index)) or (len(index) and index.max() >= len(flags)):
        raise ValueError("audit indices must be unique and within the population")
    selected = flags[index]
    return detector_interval_from_counts(
        int((selected & truth).sum()), int((~selected & truth).sum()),
        int((selected & ~truth).sum()), int((~selected & ~truth).sum()),
        int(flags.sum()), int((~flags).sum()), confidence)


def interval_cache_info():
    """Return LRU cache statistics for hypergeometric inversion."""
    return _invert_count.cache_info()._asdict()
