#!/usr/bin/env python3
"""Job list of the web corpus track, in the order of the seeds. With --val, the runs of the C4 and DCLM rows of Table IV that also score validation documents."""
import json, sys
out = []
for seed in range(5):
    for size in ("S", "M", "L"):
        out.append(dict(id=f"c_s{seed}_{size}_all", seed=seed, size=size, arm="all", budget=None))
        for budget in (30_000_000, 100_000_000):
            for arm in ("random", "ppl_low", "ppl_mid", "ppl_high", "rule", "dedup", "rule_dedup"):
                out.append(dict(id=f"c_s{seed}_{size}_{arm}_{budget // 1000000}M", seed=seed, size=size, arm=arm, budget=budget))
ARMS = ("random", "ppl_low", "ppl_mid", "ppl_high", "rule", "dedup", "rule_dedup")
for seed in range(3):
    for size in ("XS", "T", "SM", "MS", "ML"):          # more model sizes at the base budget
        for arm in ARMS: out.append(dict(id=f"c_s{seed}_{size}_{arm}_30M", seed=seed, size=size, arm=arm, budget=30_000_000))
    for budget in (3, 5, 10, 15, 20):                   # more token budgets at the middle model size
        for arm in ARMS: out.append(dict(id=f"c_s{seed}_M_{arm}_{budget}M", seed=seed, size="M", arm=arm, budget=budget * 1_000_000))
if "--val" in sys.argv:     # the version comparisons of Table IV again, each run also scored on validation documents for the task test
    out = [dict(id=f"c_s{seed}_M_{arm}_30M_val", seed=seed, size="M", arm=arm, budget=30_000_000, val=True) for seed in range(5) for arm in ARMS]
    out += [dict(id=f"c_s{seed}_M_{arm}_30M_val", seed=seed, size="M", arm=arm, budget=30_000_000, val=True) for seed in range(3) for arm in ("dclm_pool", "dclm_baseline")]
with open(sys.argv[1], "w") as f:
    for j in out: f.write(json.dumps(j) + "\n")
print(len(out))
