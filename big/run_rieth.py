#!/usr/bin/env python3
"""Large Tennessee Eastman benchmark (Rieth et al., Harvard Dataverse doi:10.7910/DVN/6C3JR1): 500 independent runs per class.
Question: with the same number of records, does the number of independent runs change task utility? And how far does a record-level split inflate the score at this scale?
No defect is injected. Records, labels and runs are the published ones. Every training set holds exactly k runs per class and the same number of records from each run (big/rieth_design.py)."""
import argparse, json, os, sys, time
from multiprocessing import Pool
import numpy as np, lightgbm as lgb
from sklearn.metrics import f1_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rieth_design import order, draw, check
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=os.path.join(REPO, "downloads", "rieth")); ap.add_argument("--out", default=os.path.join(REPO, "results", "results_rieth.json")); ap.add_argument("--threads", type=int, default=8); ap.add_argument("--procs", type=int, default=6); ap.add_argument("--seeds", type=int, default=5); A = ap.parse_args()
CACHE = f"{A.dir}/arrays.npz"
RUNS = (1, 2, 5, 10, 20, 40, 80, 160, 480)            # divisors of 480, the length of one faulty run, so every run gives the same number of records
PER_CLASS = 480
MORE = ((5, (96, 192, 384)), (480, (1, 2, 4, 8, 16)))  # more records from the same runs: 480 to 1920 per class from 5 runs, 480 to 7680 per class from 480 runs
def load():
    if os.path.exists(CACHE): z = np.load(CACHE); return {k: z[k] for k in z.files}
    import rdata, rdata.parser, rdata.conversion
    out = {}
    for tag, fn in (("ff_tr", "TEP_FaultFree_Training"), ("ff_te", "TEP_FaultFree_Testing"), ("f_tr", "TEP_Faulty_Training"), ("f_te", "TEP_Faulty_Testing")):
        t0 = time.time(); d = rdata.conversion.convert(rdata.parser.parse_file(f"{A.dir}/{fn}.RData")); df = list(d.values())[0]; print(fn, df.shape, list(df.columns)[:5], round(time.time() - t0), flush=True)
        X = df.iloc[:, 3:].to_numpy(np.float32); out[tag + "_X"] = X; out[tag + "_y"] = df.iloc[:, 0].to_numpy(np.int16); out[tag + "_run"] = df.iloc[:, 1].to_numpy(np.int32); out[tag + "_t"] = df.iloc[:, 2].to_numpy(np.int16)
    np.savez(CACHE, **out); return out
# fault-present records only, following the published protocol: training faults start after sample 20, test faults after sample 160
def table(D, tag):
    X, y, run, t = D[f"f_{tag}_X"], D[f"f_{tag}_y"], D[f"f_{tag}_run"], D[f"f_{tag}_t"]; on = 20 if tag == "tr" else 160; m = t > on
    Xn, yn, rn = D[f"ff_{tag}_X"], D[f"ff_{tag}_y"], D[f"ff_{tag}_run"]
    return np.vstack([Xn, X[m]]), np.r_[yn, y[m]].astype(int), np.r_[rn, run[m]]
def fit(X, y, seed):
    return lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=31, min_child_samples=50, reg_lambda=1.0, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_jobs=A.threads, random_state=seed, verbose=-1).fit(X, y)
def run(j):
    t0 = time.time(); seed = j["seed"]
    if j["arm"] == "split_protocol":
        # record-level random split inside one pool against a split by run, same pool and same sizes
        rng = np.random.default_rng([seed, 200]); pool = rng.choice(len(ya), 1_500_000, replace=False); p = rng.permutation(pool); cut = int(0.8 * len(p)); m = fit(Xa[p[:cut][:400000]], ya[p[:cut][:400000]], seed); s1 = f1_score(ya[p[cut:]], m.predict(Xa[p[cut:]]), average="macro")
        uruns = np.unique(ra); held = rng.choice(uruns, int(0.2 * len(uruns)), replace=False); tr_idx = np.where(~np.isin(ra, held))[0]; te_idx = np.where(np.isin(ra, held))[0]; sub = rng.choice(tr_idx, 400000, replace=False); m2 = fit(Xa[sub], ya[sub], seed); tes = rng.choice(te_idx, 300000, replace=False); s2 = f1_score(ya[tes], m2.predict(Xa[tes]), average="macro")
        return dict(j, record_split=float(s1), run_split=float(s2), sec=round(time.time() - t0))
    ids = draw(O[seed], j["k"], j["m"]); check(ids, ya, ra, j["k"], j["m"])
    m = fit(Xa[ids], ya[ids], seed); s = f1_score(yt, m.predict(Xt), average="macro")
    return dict(j, n=int(len(ids)), per_class=j["k"] * j["m"], runs_per_class=j["k"], macro_f1=float(s), sec=round(time.time() - t0))
if __name__ == "__main__":
    D = load(); Xa, ya, ra = table(D, "tr"); Xb, yb, rb = table(D, "te"); print("train", Xa.shape, "test", Xb.shape, "classes", len(np.unique(ya)), flush=True)
    te_mask = np.random.default_rng(0).random(len(yb)) < 0.25     # one quarter of the test records, all runs, enough for tight estimates
    Xt, yt = Xb[te_mask], yb[te_mask]
    res = dict(records_total=int(sum(D[k + "_X"].shape[0] for k in ("ff_tr", "ff_te", "f_tr", "f_te"))), train_records=int(len(ya)), test_records=int(len(yb)), test_records_used=int(te_mask.sum()), runs=[]); del D
    O = {seed: order(ya, ra, seed) for seed in range(A.seeds)}
    jobs = []
    for seed in range(A.seeds):
        jobs += [dict(arm="runs_fixed_records", seed=seed, k=k, m=PER_CLASS // k) for k in RUNS]     # same records per class from k runs: only the number of independent runs changes
        jobs += [dict(arm="records_fixed_runs", seed=seed, k=k, m=m) for k, ms in MORE for m in ms]    # more records from the same runs, the record count a scale indicator would report
        jobs.append(dict(arm="split_protocol", seed=seed))
    with Pool(A.procs) as pool:
        for r in pool.imap_unordered(run, jobs):
            res["runs"].append(r); print(r, flush=True); json.dump(res, open(A.out, "w"), indent=0)
    res["runs"].sort(key=lambda r: (r["seed"], r["arm"], r.get("k", 0), r.get("m", 0))); json.dump(res, open(A.out, "w"), indent=0)
    print("done", flush=True)
