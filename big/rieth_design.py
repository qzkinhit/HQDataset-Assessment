"""Training sets of the large Tennessee Eastman benchmark with an exact number of runs.
Each seed fixes an order of the runs of every class and an order of the records inside every run. A training set takes the first m records of each of the first k runs of every class.
It therefore holds exactly k runs per class with m records from each run, and the sets of one seed with the same k are nested in m."""
import numpy as np


def order(y, run, seed):
    rng = np.random.default_rng([seed, 100])
    key = y.astype(np.int64) * 1_000_000 + run.astype(np.int64)
    idx = np.lexsort((rng.random(len(y)), key))          # the records of one (class, run) are contiguous and in a seeded order
    ks = key[idx]; starts = np.r_[0, np.flatnonzero(np.diff(ks)) + 1]; ends = np.r_[starts[1:], len(idx)]
    groups = {}
    for s, e in zip(starts, ends): groups.setdefault(int(y[idx[s]]), {})[int(run[idx[s]])] = idx[s:e]
    runs = {c: rng.permutation(np.array(sorted(g))) for c, g in sorted(groups.items())}
    return groups, runs


def draw(o, k, m):
    groups, runs = o; ids = []
    for c, rs in runs.items():
        if len(rs) < k: raise ValueError(f"class {c} has {len(rs)} runs, fewer than {k}")
        for r in rs[:k]:
            g = groups[c][int(r)]
            if len(g) < m: raise ValueError(f"run {r} of class {c} has {len(g)} records, fewer than {m}")
            ids.append(g[:m])
    return np.concatenate(ids)


def check(ids, y, run, k, m):
    """every class holds exactly k runs and m records from each of them"""
    for c in np.unique(y):
        u, n = np.unique(run[ids][y[ids] == c], return_counts=True)
        if len(u) != k or not (n == m).all(): raise AssertionError(f"class {c}: {len(u)} runs, {n.min()} to {n.max()} records per run")
