"""Score version-selection rules on the recorded table runs of HQD-Bench without training a model.

Each group of runs holds the candidate versions of one table under one model family and one seed:
11 tables with benchmark errors, 5 model families and 10 seeds in results/results_decision_fine.jsonl.
A rule reads the records of the candidates and returns the key (action, share) of the version it
trains on. The script reports the mean test gain of each rule over the raw table, in points of
Macro-F1 for classification and of R^2 for regression, next to the static rule,
task tests on n validation records and the best version in hindsight.

    python examples/evaluate_rule.py
"""
import argparse
import collections
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from hqd_assess.selection import static_rule, validation_score_at  # noqa: E402

RAW = ("keep", 0.0)


def my_rule(arms):
    """Replace this function with your own rule. A rule returns one candidate, or a list of candidates that count equally. This one always repairs half of the dirty records."""
    return ("repair_records", 0.5)


def task_test(n):
    """The candidates with the highest validation score on n records, tied candidates count equally as in the paper."""
    def rule(arms):
        top = max(validation_score_at(r["val"], n) for r in arms.values())
        return [key for key, r in arms.items() if validation_score_at(r["val"], n) == top]
    return rule


RULES = {
    "static rule": static_rule,
    "my_rule (repair half)": my_rule,
    "task test, n=25": task_test(25),
    "task test, n=100": task_test(100),
    "task test, n=400": task_test(400),
    "task test, n=800": task_test(800),
}


def choose(rule, arms):
    """Pass selection inputs to a rule while keeping held-out outcomes in the evaluator."""
    inputs = {key: {name: value for name, value in record.items() if name not in ("test", "score")}
              for key, record in arms.items()}
    return rule(inputs)


def load(path, min_candidates=14):
    groups = collections.defaultdict(dict)
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if "error" not in r and "test" in r:
                groups[(r["ds"], r["model"], r["seed"])][(r["action"], r["f"])] = r
    return [arms for arms in groups.values() if RAW in arms and len(arms) >= min_candidates]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default=os.path.join(ROOT, "results", "results_decision_fine.jsonl"))
    a = ap.parse_args()
    groups = load(a.results)
    runs = sum(len(arms) for arms in groups)
    print(f"{len(groups)} groups of candidate versions, {runs} recorded runs")
    print(f"{'rule':30s} {'classification':>15s} {'regression':>11s}")
    for name, rule in list(RULES.items()) + [("best in hindsight", None)]:
        gains = collections.defaultdict(list)
        for arms in groups:
            choice = choose(rule, arms) if rule is not None else max(arms, key=lambda key: arms[key]["test"])
            keys = choice if isinstance(choice, list) else [choice]
            gains[arms[RAW]["task"]].append(100 * (statistics.mean(arms[k]["test"] for k in keys) - arms[RAW]["test"]))
        print(f"{name:30s} {statistics.mean(gains['cls']):15.2f} {statistics.mean(gains['reg']):11.2f}")


if __name__ == "__main__":
    main()
