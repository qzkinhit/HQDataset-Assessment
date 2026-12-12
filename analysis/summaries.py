#!/usr/bin/env python3
"""Aggregate non-tabular track metrics into JSON files consumed by make_numbers.py."""
import collections, json, math, os, statistics as st, sys
import big_tables
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
def load(fn):
    p = os.path.join(R, fn); return json.load(open(p)) if os.path.exists(p) else None
def jsonl(fn):
    p = os.path.join(R, fn); out = []
    if os.path.exists(p):
        for l in open(p):
            try: out.append(json.loads(l))
            except Exception: pass
    return out
def dump(fn, d): json.dump(d, open(os.path.join(R, fn), "w"), indent=0, ensure_ascii=False)
def m(x):
    x = list(x); return st.mean(x) if x else float("nan")
def sci(n):
    if n >= 1e8: return f"${n / 1e8:.2f}\\times 10^8$"
    if n >= 1e6: return f"${n / 1e6:.2f}\\times 10^6$"
    if n >= 1e4: return f"${n / 1e4:.2f}\\times 10^4$"
    return f"{int(n)}"

V = {}; rows = {}
for r in jsonl("results_vision.jsonl"): rows[r["id"]] = r
rows = list(rows.values())
if rows:
    def sel(f): return [r for r in rows if f(r)]
    base = sel(lambda r: r["ds"] == "cifar100" and "noise" not in r and "coverage" not in r and "scale" not in r and r["arch"] == "resnet18")
    noisy = sel(lambda r: r["ds"] == "cifar100" and r.get("noise") == "noisy_label" and r.get("action") == "keep" and r["arch"] == "resnet18"); dele = sel(lambda r: r["ds"] == "cifar100" and r.get("noise") == "noisy_label" and r.get("action") == "delete" and r.get("f") == 1.0 and r["arch"] == "resnet18")
    cov1 = sel(lambda r: r.get("coverage") == 1 and r["arch"] == "resnet18"); sc2 = sel(lambda r: r.get("scale") == .2 and r["arch"] == "resnet18"); cov5 = sel(lambda r: r.get("coverage") == 5 and r["arch"] == "resnet18")
    if noisy and base: V["VisNoisyAcc"] = f"{m(r['score'] for r in noisy):.3f}"; V["VisCleanAcc"] = f"{m(r['score'] for r in base):.3f}"; V["VisGain"] = f"{m(r['score'] for r in base) - m(r['score'] for r in noisy):.3f}"
    if dele and base: V["VisDelGap"] = f"{100 * (m(r['score'] for r in base) - m(r['score'] for r in dele)):.1f}"
    if cov1:
        gap = 100 * (m(r["score_seen_sub"] for r in cov1) - m(r["score_unseen_sub"] for r in cov1)); V["VisCovGap"] = f"{gap:.0f}"; V["VisCovGapB"] = f"{gap:.0f}"; V["VisCovK"] = "1"
    if sc2 and cov5: V["VisScaleDrop"] = f"{100 * (m(r['score'] for r in cov5) - m(r['score'] for r in sc2)):.0f}"
    if cov1 and cov5: V["VisUnseenDrop"] = f"{100 * (m(r['score'] for r in cov5) - m(r['score_unseen_sub'] for r in cov1)):.0f}"; V["VisCovDrop"] = f"{100 * (m(r['score'] for r in cov5) - m(r['score'] for r in cov1)):.0f}"; V["VisCovOverScale"] = f"{(m(r['score'] for r in cov5) - m(r['score'] for r in cov1)) / (m(r['score'] for r in cov5) - m(r['score'] for r in sc2)):.1f}" if sc2 else ""
    V["RunsVisionN"] = f"{len(sel(lambda r: 'coverage' not in r and 'scale' not in r))}"; V["RunsVisionC"] = f"{len(sel(lambda r: 'coverage' in r or 'scale' in r))}"
F = load("results_fair.json")
if F and F["cifar100"]["runs"]:
    c = F["cifar100"]; V["FairShare"] = f"{100 * c['share']:.1f}"; V["FairDrop"] = f"{100 * (m(r['dup'] for r in c['runs']) - m(r['rest'] for r in c['runs'])):.1f}"
dump("numbers_vision.json", V)

X = load("results_taxi.json"); X2 = load("results_taxi_100k.json"); Tx = {}
if X:
    months = sorted(X["months"]); idx = {k: i for i, k in enumerate(months)}; anyr = [100 * X["months"][k]["any_rule"] for k in months]
    Tx.update(TaxiMonths=f"{len(months)}", TaxiRecords=sci(X.get("records_total", sum(v["records"] for v in X["months"].values()))), TaxiRuleLo=f"{min(anyr):.1f}", TaxiRuleHi=f"{max(anyr):.1f}")
    H = collections.defaultdict(lambda: collections.defaultdict(list)); byk = collections.defaultdict(list)
    for r in X["runs"]:
        for k, v in r["r2"].items():
            H[r["arm"]][idx[k] - idx[r["train_month"]]].append(v)
            if r["arm"] == "raw" and k > r["train_month"]: byk[k].append(v)
    hz = 48 if H["raw"].get(48) else max(H["raw"]); Tx.update(TaxiHorizon=f"{hz}", TaxiRzero=f"{m(H['raw'][0]):.3f}", TaxiRlate=f"{m(H['raw'][hz]):.3f}")
    def by_month(arm):
        g = collections.defaultdict(list)
        for r in X["runs"]:
            if r["arm"] == arm: g[r["train_month"]].append(r["r2"])
        return {tm: {k: m(c[k] for c in cs if k in c) for k in set().union(*cs)} for tm, cs in g.items()}
    raw, flt = by_month("raw"), by_month("rule_filtered")
    def at(curve, tm, h):
        i = idx[tm] + h; return curve.get(months[i]) if i < len(months) else None
    drop = {tm: at(cv, tm, 1) - at(cv, tm, hz) for tm, cv in raw.items() if at(cv, tm, 1) is not None and at(cv, tm, hz) is not None}
    pre = [v for k, v in drop.items() if k <= "2020-01"]; cov = [v for k, v in drop.items() if "2020-01" < k <= "2020-12"]
    if pre: Tx.update(TaxiDropPre=f"{m(pre):.3f}", TaxiNPre=f"{len(pre)}")
    if cov: Tx.update(TaxiDropCovid=f"{m(cov):.3f}", TaxiNCovid=f"{len(cov)}")
    # filtering against the raw model of the same training month, at the same horizon
    pair = [abs(at(flt[k], k, hz) - at(raw[k], k, hz)) for k in flt if k in raw and at(flt[k], k, hz) is not None and at(raw[k], k, hz) is not None]
    if pair: Tx["TaxiFilterGain"] = f"{m(pair):.3f}"
    # rule violations as a signal: models trained before the first large change, month to month after the last training month
    fixed = {k: cv for k, cv in raw.items() if k <= "2020-01"}
    if fixed:
        anyr_ = {k: 100 * X["months"][k]["any_rule"] for k in months}; cs = []
        def corr(a, b):
            ma, mb = m(a), m(b); d = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)); return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / d if d else float("nan")
        for tm, cv in fixed.items():
            ks = [k for k in months if k > tm and k in cv]
            if len(ks) > 3: cs.append(corr([anyr_[k] for k in ks], [cv[k] for k in ks]))
        if cs: Tx["TaxiCorrMed"] = f"{st.median(cs):.2f}".replace("-", "$-$")
        last = max(fixed); ks = [k for k in months if k > last and all(k in cv for cv in fixed.values())]; mean_r = {k: m(cv[k] for cv in fixed.values()) for k in ks}
        trig = [(abs(anyr_[b] - anyr_[a]) > 2, abs(mean_r[b] - mean_r[a]) > .05) for a, b in zip(ks, ks[1:])]
        Tx.update(TaxiTrigN=f"{sum(1 for t, _ in trig if t)}", TaxiTrigHit=f"{sum(1 for t, h in trig if t and h)}", TaxiRestN=f"{sum(1 for t, _ in trig if not t)}", TaxiRestHit=f"{sum(1 for t, h in trig if not t and h)}")
    X3 = load("results_taxi_sizes.json"); X4 = load("results_taxi_monthly.json")     # a configuration stored in two files is one training
    Tx["RunsTaxi"] = f"{len({(r['seed'], r['arm'], r['size'], r['requested_size'], r['train_month']) for Y in (X, X2, X3, X4) if Y for r in Y['runs']})}"
dump("numbers_taxi.json", Tx)

Cc = {}; CO = jsonl("results_corpus.jsonl")
if CO: Cc["RunsCorpus"] = f"{len(CO)}"
Z = load("corpus_stats.json")
if Z: Cc["CorpusDocs"] = sci(Z["docs"])
TX = list({r.get("id", i): r for i, r in enumerate(jsonl("results_text.jsonl") + jsonl("results_text_more.jsonl"))}.values())
if TX:
    def tm(fld, rate): return m(r[fld] for r in TX if r.get("defects") == {"contamination": rate} and fld in r)
    Cc["LeakLeaked"] = f"{tm('nll_leaked', .2):.3f}"; Cc["LeakUnseen"] = f"{tm('nll_unseen', .2):.3f}"; Cc["LeakDrop"] = f"{tm('nll', .05) - tm('nll', .4):.3f}"; Cc["LeakGap"] = f"{tm('nll_unseen', .2) - tm('nll_leaked', .2):.3f}"; Cc["RunsText"] = f"{len(TX)}"
dump("numbers_corpus.json", Cc)

MM = {}; M = list({r.get("id", i): r for i, r in enumerate(jsonl("results_multimodal.jsonl") + jsonl("results_multimodal_fine.jsonl"))}.values())
if M:
    def mm(d, rate, fld="score"): return m(r[fld] for r in M if r.get("defects") == {d: rate} and r.get(fld) is not None)
    MM["MMrecords"] = f"{max(r['n_train'] for r in M) + 1000}"; MM["MMauc"] = f"{mm('mismatch', .2, 'detect_auc'):.3f}"; MM["MMdrop"] = f"{100 * (mm('mismatch', .1) - mm('mismatch', .4)):.1f}"; MM["MMother"] = f"{100 * max(mm(d, .1) - mm(d, .4) for d in ('duplicate', 'scale')):.1f}"; MM["RunsMM"] = f"{len(M)}"
    MM["MMraw"] = f"{mm('mismatch', .2, 'consistency_est'):.3f}"; MM["MMtrue"] = f"{mm('mismatch', .2, 'consistency_true'):.3f}"; MM["MMcorr"] = f"{mm('mismatch', .2, 'consistency_corrected'):.3f}"; MM["MMgap"] = f"{100 * abs(mm('mismatch', .2, 'consistency_est') - mm('mismatch', .2, 'consistency_true')):.1f}"
dump("numbers_mm.json", MM)

D = {}; rows = [r for r in jsonl("results_decision.jsonl") if "test" in r]; fine = [r for r in jsonl("results_decision_fine.jsonl") if "test" in r]
if len(fine) >= len(rows): rows = fine   # same runs and scores with more validation sizes
if rows:
    G = collections.defaultdict(dict)
    for r in rows: G[(r["ds"], r["model"], r["seed"])][(r["action"], r["f"])] = r
    def replay(task, ns, only=None, keep=None, groups=None):
        out = {"static": [], "oracle": [], **{n: [] for n in ns}}
        for k, arms in (G if groups is None else groups).items():
            if ("keep", 0.0) not in arms or len(arms) < 14 or arms[("keep", 0.0)]["task"] != task or (only and k[0] != only) or (keep and not keep(k)): continue
            base = arms[("keep", 0.0)]["test"]; P = lambda r: r["rate_missing"] + r["rate_domain"] + r["rate_value"] + r["rate_label"]; s0 = min(arms.values(), key=lambda r: (P(r), -r["n_train"])); out["static"].append(s0["test"] - base); out["oracle"].append(max(r["test"] for r in arms.values()) - base)
            for n in ns:
                def v(r):
                    av = sorted(int(x) for x in r["val"]); use = max([x for x in av if x <= n] or av[:1]); return r["val"][str(use)]
                top = max(v(r) for r in arms.values()); out[n].append(m([r["test"] for r in arms.values() if v(r) == top]) - base)     # tied candidates count equally, as in Table III
        return out
    cl = replay("cls", (25, 100)); re_ = replay("reg", (100,))
    D.update(DecSmallN="25", DecMidN="100", DecStaticCls=f"{100 * m(cl['static']):.1f}", DecSmallCls=f"{100 * m(cl[25]):.1f}", DecMidCls=f"{100 * m(cl[100]):.1f}", DecOracleCls=f"{100 * m(cl['oracle']):.1f}", DecStaticReg=f"{100 * m(re_['static']):.1f}", DecMidReg=f"{100 * m(re_[100]):.1f}", RunsDecision=f"{len(rows)}")
    if m(cl["static"]): D.update(DecRatioSmall=f"{m(cl[25]) / m(cl['static']):.1f}", DecRatioMid=f"{m(cl[100]) / m(cl['static']):.1f}")
    if m(cl["oracle"]): D["DecOracleShare"] = f"{100 * m(cl[100]) / m(cl['oracle']):.0f}"; D["DecStaticShare"] = f"{100 * m(cl['static']) / m(cl['oracle']):.0f}"
    for ds, tag in (("flights", "Flights"), ("hospitals", "Hospitals")):
        o = replay("cls", (100,), ds)
        if o["static"]: D[f"Dec{tag}"] = f"{100 * m(o[100]):.1f}"; D[f"Dec{tag}Static"] = f"{100 * m(o['static']):.1f}"; D[f"Dec{tag}Ratio"] = f"{m(o[100]) / m(o['static']):.1f}"
    # where the advantage of the task test comes from: the two tables whose clean attributes determine the target, and KNN
    DEP = ("flights", "hospitals")
    for tag, keep in (("Other", lambda k: k[0] not in DEP), ("Knn", lambda k: k[1] == "knn"), ("NoKnn", lambda k: k[1] != "knn")):
        o = replay("cls", (100,), keep=keep); D[f"Dec{tag}Static"] = f"{100 * m(o['static']):.2f}".replace("-", "$-$"); D[f"Dec{tag}Task"] = f"{100 * m(o[100]):.2f}".replace("-", "$-$")
    D["DecOtherN"] = f"{len({k[0] for k, a in G.items() if ('keep', 0.0) in a and a[('keep', 0.0)]['task'] == 'cls' and k[0] not in DEP})}"
    # whole entities held out (study/run_decision_group.py): the tables whose records name a flight, a hospital or a player
    grp = [r for r in jsonl("results_decision_group.jsonl") if "test" in r]
    if grp:
        H = collections.defaultdict(dict)
        for r in grp: H[(r["ds"], r["model"], r["seed"])][(r["action"], r["f"])] = r
        for ds, tag in (("flights", "Fl"), ("hospitals", "Ho"), ("soccer_full", "So")):
            for split, GG in (("Row", G), ("Grp", H)):
                o = replay("cls", (100,), ds, groups=GG); base = [a[("keep", 0.0)]["test"] for k, a in GG.items() if k[0] == ds and ("keep", 0.0) in a and len(a) >= 14]
                if o["static"]: D.update({f"{split}{tag}Raw": f"{m(base):.3f}", f"{split}{tag}Static": f"{m(base) + m(o['static']):.3f}", f"{split}{tag}Task": f"{m(base) + m(o[100]):.3f}", f"{split}{tag}Best": f"{m(base) + m(o['oracle']):.3f}", f"{split}{tag}Rep": f"{100 * m(o['static']):.1f}", f"{split}{tag}N": f"{len(o['static'])}"})
        # the classification tables with the entity tables held out by entity and the other tables split by row, as a deployment that meets new flights, hospitals and players
        mix = {k: a for k, a in G.items() if k[0] not in ("flights", "hospitals", "soccer_full")}; mix.update(H); o = replay("cls", (100,), groups=mix)
        if m(o["oracle"]): D["DecOracleShareGrp"] = f"{100 * m(o[100]) / m(o['oracle']):.0f}"; D["DecStaticShareGrp"] = f"{100 * m(o['static']) / m(o['oracle']):.0f}"
        D["GrpRuns"] = f"{len(grp)}"; D["GrpGapMax"] = f"{max(100 * (float(D[f'Grp{t}Best']) - float(D[f'Grp{t}Static'])) for t in ('Fl', 'Ho', 'So')):.1f}"     # how far the static choice stays from the best version in hindsight
    # the size at which the mean gain on the classification tables passes the static rule, and the tables where a task test is not below it
    SZ = sorted({int(x) for r in rows for x in r["val"]}); allc = replay("cls", SZ); cross = [n for n in SZ if m(allc[n]) >= m(allc["static"])]
    if cross: D["DecCrossN"] = f"{cross[0]}"
    WIN = 400; D["DecWinSize"] = f"{WIN}"; win = 0; tabs = sorted({k[0] for k in G})
    for ds in tabs:
        task = next(a[("keep", 0.0)]["task"] for k, a in G.items() if k[0] == ds and ("keep", 0.0) in a); o = replay(task, (WIN,), ds); win += round(m(o[WIN]), 3) >= round(m(o["static"]), 3)
    D["DecWinN"] = f"{win}"
dump("numbers_decision.json", D)
# the four table grids share fits with the same configuration, each fit counts once
fit_key = lambda r: tuple(r.get(k) for k in ("ds", "model", "seed", "action", "f", "error_type", "method", "split"))
fits = {fit_key(r) for fn in ("results_real_tables.jsonl", "results_tables_fine.jsonl", "results_decision_fine.jsonl", "results_cleanml.jsonl", "results_decision_group.jsonl") for r in jsonl(fn) if "error" not in r}
tot = len(fits); T = load("tables_summary.json"); C = load("case_tep.json"); tot += sum(3 if r["arm"] == "repair" else 1 for r in C["runs"]) if C else 0
base_k = {(r["ds"], r["model"], r["seed"], r["action"], r["f"]) for r in jsonl("results_real_tables.jsonl") if "score" in r}; fine_k = {(r["ds"], r["model"], r["seed"], r["action"], r["f"]) for r in jsonl("results_tables_fine.jsonl") if "score" in r} - base_k; W_ = [r for r in jsonl("results_tep_windows.jsonl") if "macro_f1" in r]; tot += len(W_)
D["RunsTablesAll"] = f"{(T['n_runs'] if T else 0) + len(fine_k) + int(D.get('RunsDecision', 0)) + int(D.get('GrpRuns', 0))}"; D["RunsCaseAll"] = f"{(sum(3 if r['arm'] == 'repair' else 1 for r in C['runs']) if C else 0) + len(W_)}"; dump("numbers_decision.json", D)
Q = load("results_rieth.json"); tot += sum(2 if r["arm"] == "split_protocol" else 1 for r in Q["runs"]) if Q else 0; tot += len(jsonl("results_rieth_models.jsonl")); tot += int(V.get("RunsVisionN", 0)) + int(V.get("RunsVisionC", 0)) + int(Tx.get("RunsTaxi", 0)) + int(Cc.get("RunsCorpus", 0)) + len(jsonl("results_multimodal.jsonl")) + sum(len(jsonl(fn)) for fn in ("results_wilds.jsonl", "results_datacomp.jsonl", "results_mirflickr.jsonl", "results_synth.jsonl", "results_synth_budget.jsonl", "results_llm_tables.jsonl"))
rec = 0; rec += X.get("records_total", 0) if X else 0; rec += Q.get("records_total", 0) if Q else 0
tot += sum(1 for r in jsonl("results_vision_fine.jsonl") if "error" not in r); rec = sum(big_tables.records(R).values())
# one training per configuration: a rerun of a stored table fit counts once, replays of stored predictions and language model inference do not train
stored = {(r["ds"], r["model"], r["seed"], r["action"], r["f"]) for fn in ("results_real_tables.jsonl", "results_tables_fine.jsonl", "results_decision_fine.jsonl") for r in jsonl(fn) if "error" not in r}
tot += sum(1 for r in jsonl("results_random_delete.jsonl") if "error" not in r and (r.get("action") == "random_delete" or (r["ds"], r["model"], r["seed"], r["action"], r["f"]) not in stored))
tot += int(Cc.get("RunsText", 0)) + sum(1 for r in jsonl("results_multimodal_fine.jsonl") if "error" not in r)
# run time of the same trainings, from the seconds stored with each run: a table fit is timed once, a taxi configuration once
sec = lambda R: sum(r.get("sec", 0) or 0 for r in R if "error" not in r)
fit_sec = {}
for fn in ("results_real_tables.jsonl", "results_tables_fine.jsonl", "results_decision_fine.jsonl", "results_cleanml.jsonl", "results_decision_group.jsonl"):
    for r in jsonl(fn):
        if "error" not in r: fit_sec.setdefault(fit_key(r), r.get("sec", 0) or 0)
taxi_sec = {(r["seed"], r["arm"], r["size"], r["requested_size"], r["train_month"]): r.get("sec", 0) for fn in ("results_taxi.json", "results_taxi_100k.json", "results_taxi_sizes.json", "results_taxi_monthly.json") if load(fn) for r in load(fn)["runs"]}
hours = sum(fit_sec.values()) + sum(taxi_sec.values()) + sec([r for r in jsonl("results_random_delete.jsonl") if r.get("action") == "random_delete" or (r["ds"], r["model"], r["seed"], r["action"], r["f"]) not in stored])
hours += sum(sec(jsonl(fn)) for fn in ("results_vision.jsonl", "results_vision_fine.jsonl", "results_corpus.jsonl", "results_synth.jsonl", "results_synth_budget.jsonl", "results_tep_windows.jsonl", "results_text.jsonl", "results_text_more.jsonl", "results_llm_tables.jsonl", "results_rieth_models.jsonl", "results_multimodal.jsonl", "results_multimodal_fine.jsonl", "results_datacomp.jsonl", "results_wilds.jsonl", "results_mirflickr.jsonl"))
hours += sum(r.get("sec", 0) for Y in (C, Q) if Y for r in Y["runs"])
dump("numbers_totals.json", dict(StudyRuns=f"{tot}", StudyRecords=sci(rec), StudyHours=f"{round(hours / 3600, -1):.0f}"))
print(dict(V=V, Tx=Tx, Cc=Cc, MM=MM, D=D, tot=tot, rec=rec))
