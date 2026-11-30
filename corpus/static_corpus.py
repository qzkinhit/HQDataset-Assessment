#!/usr/bin/env python3
"""Static rates of the C4 shards from the arrays of prep_corpus.py. rule_fail is the share of documents that fail the rule filter of run_corpus.py, near_duplicate is the share of documents in a near-duplicate group of two or more, and held_out_near_duplicate the same share among the 4000 held-out documents that run_corpus.py scores. The dataset table and the main table read the result.
Usage: static_corpus.py CORPUS_DIR OUT_JSON"""
import json, sys, zlib
import numpy as np
D, OUT = sys.argv[1], sys.argv[2]; z = np.load(f"{D}/c4.npz"); group = np.load(f"{D}/c4_group.npy"); n = len(group)
rule = (z["alpha"] >= .6) & (z["rep"] <= .3) & (z["stop"] >= .1) & (z["words"] >= 50); gs, count = np.unique(group, return_counts=True)
# the held-out documents that run_corpus.py scores: the 2% split by document hash with at least 32 tokens, 4000 of them drawn with seed 99
LEN = np.diff(z["offsets"]); hold = np.array([zlib.crc32(str(i).encode()) % 100 for i in range(n)]) < 2; H = np.where(hold & (LEN >= 32))[0]
ev = np.random.default_rng(99).choice(H, min(4000, len(H)), replace=False); size = dict(zip(gs.tolist(), count.tolist())); dup = np.array([size[g] > 1 for g in group[ev].tolist()])
out = dict(rule_fail=1 - float(rule.mean()), near_duplicate=float(count[count > 1].sum() / n), docs=int(n), held_out_near_duplicate=float(dup.mean()), held_out_docs=int(len(ev)))
json.dump(out, open(OUT, "w")); print(out)
