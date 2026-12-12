#!/usr/bin/env python3
"""Static scores of the two image sets of the protocol group that native/static_native.py does not scan, CIFAR-10.1 and the CIFAR-100 training set from which the coverage track removes fine classes.
The rates are missing labels, labels outside the label set and exact duplicate images, as for Camelyon17, and they enter the formula of GB/T 48562-2026 with the other five items at full marks.
The coverage track trains on reduced sets that keep one fine class of every superclass. They are rebuilt here from the job strings of study/make_jobs.py, as study/run_vision.py draws them, and scored in the same way.
Their mean score is the static score of the coverage row of Table III, and the share of fine classes they keep is the coverage that a count of the classes reports before any training.
The scores are added to results/static_native.json and results/static_native_detail.json."""
import argparse, hashlib, json, os, pickle, tarfile, zlib
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--native", default="."); ap.add_argument("--cifar100", help="cifar-100-python.tar.gz of the official source"); ap.add_argument("--out", default="results"); A = ap.parse_args()
def P(*rates): return 100 * (8 - sum(rates)) / 8
def scan(X, y, classes):
    dup = len(X) - len({hashlib.blake2b(np.ascontiguousarray(x).tobytes(), digest_size=8).digest() for x in X})
    rates = dict(missing=float(np.mean(y < 0)), format=float(np.mean(~np.isin(y, np.arange(classes)))), duplicates=dup / len(X))
    return dict(records=int(len(X)), duplicate_records=int(dup), rates=rates, P=P(*rates.values()))
out = {}
X = np.load(os.path.join(A.native, "cifar10.1_v6_data.npy")); y = np.load(os.path.join(A.native, "cifar10.1_v6_labels.npy")).astype(int); out["cifar101"] = scan(X, y, 10)
with tarfile.open(A.cifar100) as t: d = pickle.load(t.extractfile("cifar-100-python/train"), encoding="latin1")
full = scan(np.asarray(d["data"]), np.asarray(d["fine_labels"]), 100)
X, fine, coarse = np.asarray(d["data"]), np.asarray(d["fine_labels"]), np.asarray(d["coarse_labels"]); subs = []
for arch in ("resnet18", "vgg11"):
    for seed in range(10):
        job = json.dumps(dict(id=f"v_super_{arch}_s{seed}_cov1", ds="cifar100", arch=arch, seed=seed, coverage=1))
        rng = np.random.default_rng(zlib.crc32(job.encode()) % (2 ** 32)); seen = np.zeros(100, bool)
        for c in range(20): sub = np.unique(fine[coarse == c]); seen[rng.permutation(sub)[:1]] = True
        m = seen[fine]; s = scan(X[m], coarse[m], 20); subs.append(dict(job=f"v_super_{arch}_s{seed}_cov1", fine_classes=int(seen.sum()), **s))
out["coverage"] = dict(full_training_set=full, reduced_sets=subs, P=float(np.mean([s["P"] for s in subs])), P_min=float(min(s["P"] for s in subs)), fine_class_share=float(np.mean([s["fine_classes"] for s in subs]) / 100))
for k, v in out.items(): print(k, {a: b for a, b in v.items() if a != "reduced_sets"}, flush=True)
for fn, f in (("static_native.json", lambda v: round(v["P"], 3)), ("static_native_detail.json", lambda v: v)):
    p = os.path.join(A.out, fn); s = json.load(open(p)); s.update({k: f(v) for k, v in out.items()}); json.dump(s, open(p, "w"), indent=0)
