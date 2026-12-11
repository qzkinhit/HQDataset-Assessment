#!/usr/bin/env python3
"""Consistency of the kept image-text pairs with the CLIP threshold taken from the COCO pairs outside the test part of each seed.
The threshold is the 5th percentile of the similarity of matched COCO pairs. run_datacomp.py and run_mirflickr.py now leave the test part of the seed out of it, and this script applies the same threshold to the stored runs, whose selections it rebuilds from the seed, without training. It rewrites the fields consistency and tau of results_datacomp.jsonl and results_mirflickr.jsonl and prints whether the static rule changes its choice."""
import argparse, json, os, sys, zlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import run_datacomp as C
ap = argparse.ArgumentParser(); ap.add_argument("--native", default="."); ap.add_argument("--feats"); ap.add_argument("--results", default="results"); A = ap.parse_args()
z = np.load(os.path.join(A.native, "coco_clip.npz")); Ic, Tc = z["img"].astype(np.float32), z["txt"].astype(np.float32); S = (Ic * Tc).sum(1)
def tau(seed):
    p = np.random.default_rng(seed + 11).permutation(len(S)); keep = np.ones(len(S), bool); keep[p[1000:2000]] = False; return float(np.percentile(S[keep], 5))
def static_choice(rows):
    out = {}
    for r in rows:
        out.setdefault(r["seed"], []).append(r)
    pick = {}
    for s, a in out.items():
        top = max(v["consistency"] for v in a); pick[s] = max((v for v in a if v["consistency"] == top), key=lambda v: v["n_kept"])["id"]
    return pick
def redo(fn, sim, rule, first, key):
    p = os.path.join(A.results, fn); rows = [json.loads(l) for l in open(p)]; before = static_choice([r for r in rows if "error" not in r]); changed = 0
    for r in rows:
        if "error" in r: continue
        rng = np.random.default_rng(zlib.crc32(json.dumps(key(r)).encode()) % (2 ** 32)); ids = C.select(r["arm"], r["frac"], sim, rule, first, rng); assert len(ids) == r["n_kept"], (fn, r["id"])
        t = tau(r["seed"]); c = float((sim[ids] > t).mean()); changed += abs(c - r["consistency"]) > 1e-12; r["consistency"], r["tau"] = c, t
    after = static_choice([r for r in rows if "error" not in r])
    print(fn, "runs", len(rows), "consistency changed", changed, "static choice changed on", sum(before[s] != after[s] for s in before), "of", len(before), "seeds", flush=True)
    with open(p, "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
import pyarrow.parquet as pq
t = pq.read_table(f"{A.native}/datacomp/0020f0cbd157d470aa56bea08e304b90.parquet", columns=["text", "clip_b32_similarity_score"]); texts = t.column("text").to_pylist(); sim = np.array(t.column("clip_b32_similarity_score").to_pylist(), np.float32)
redo("results_datacomp.jsonl", sim, C.text_rule(texts), C.text_first(texts), lambda r: [r["seed"], r["arm"], r["frac"]])
f = np.load(A.feats, allow_pickle=True); I, T, tags = f["img"], f["txt"], f["tags"].tolist(); po = np.random.default_rng(7).permutation(len(I))[5000:]
redo("results_mirflickr.jsonl", (I[po] * T[po]).sum(1), C.text_rule([tags[i] for i in po]), C.text_first([tags[i] for i in po]), lambda r: ["mir", r["seed"], r["arm"], r["frac"]])
