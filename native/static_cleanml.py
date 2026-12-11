#!/usr/bin/env python3
"""Static error rates of the CleanML versions. For every table, error type and version, the raw one included, the script finds the share of training records with an error of that type. The rules are the same for every version and come from the benchmark and the raw training part.
missing_values   a missing value
duplicates       a repeated key
inconsistency    a spelling that the benchmark lists as inconsistent
outliers         a number outside three standard deviations, outside 1.5 interquartile ranges or marked by an Isolation Forest, the median of the three shares
The static rule of the paper takes the version with the lowest share, analysis/big_tables.py reads the file."""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_cleanml as M     # sets the thread limits
import numpy as np, pandas as pd
from sklearn.ensemble import IsolationForest
def numbers(df, cols): return np.column_stack([pd.to_numeric(df[c], errors="coerce").values.astype(float) for c in cols]) if cols else np.zeros((len(df), 0))
def fit(X):
    """per column the bounds of the two ranges and an Isolation Forest, from the raw training part"""
    out = []
    for j in range(X.shape[1]):
        x = X[:, j][np.isfinite(X[:, j])]; m, s = x.mean(), x.std(); a, b = np.percentile(x, [25, 75]); out.append(((m - 3 * s, m + 3 * s), (a - 1.5 * (b - a), b + 1.5 * (b - a)), IsolationForest(contamination=.01, random_state=0).fit(x.reshape(-1, 1))))
    return out
def outlier_share(X, D):
    hit = np.zeros((3, len(X)), bool)
    for j, (sd, iqr, forest) in enumerate(D):
        x = X[:, j]; ok = np.isfinite(x)
        for k, (lo, hi) in enumerate((sd, iqr)): hit[k] |= ok & ((x < lo) | (x > hi))
        if ok.any(): u, inv = np.unique(x[ok], return_inverse=True); hit[2, np.where(ok)[0]] |= (forest.predict(u.reshape(-1, 1)) == -1)[inv]
    return float(np.median(hit.mean(axis=1)))
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--repo"); ap.add_argument("--out"); A = ap.parse_args(); A.repo, A.out = os.path.abspath(A.repo), os.path.abspath(A.out); M.init(A.repo); import clean_cleanml as C; res = {}
    for n in C.NAMES:
        ds = M.TABLES[n]
        for err in ds["error_types"]:
            rates = {}; D = cols = bad = None
            for me in C.methods(ds, err):
                if not os.path.exists(f"data/{n}/{err}/{me}_train.csv"): continue
                df = M.read("data", ds, err, me, "train")
                if err == "missing_values": r = float(df.isna().any(axis=1).mean())
                elif err == "duplicates": r = float(df.duplicated(subset=ds["key_columns"], keep="first").mean())
                elif err == "inconsistency":
                    if bad is None: import schema.clean_method as S; cl = S.InconsistencyCleaner(); cl.fit(ds, None); bad = {k for k, v in cl.incon_dict.items() if k == k and k != v}
                    r = float(df.isin(bad).any(axis=1).mean())
                elif err == "outliers":
                    if D is None: cols = [c for c in df.columns if c != ds["label"] and c not in ds.get("categorical_variables", []) and pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]; D = fit(numbers(df, cols))     # the raw version comes first
                    r = outlier_share(numbers(df, cols), D)
                else: continue
                rates[me] = dict(share=round(r, 6), records=int(len(df)))
            if rates: res.setdefault(n, {})[err] = rates; print(n, err, {k: v["share"] for k, v in rates.items()}, flush=True)
    json.dump(res, open(A.out, "w"), indent=0)
