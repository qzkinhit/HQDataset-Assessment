"""The examples run on the data of the repository."""
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(script, *args):
    out = subprocess.run([sys.executable, os.path.join(ROOT, "examples", script), *args], capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr
    return out.stdout


def test_tep_example_reports_the_scan_and_the_claims():
    text = run("tep_assessment.py", "--no-task")
    assert "31700" in text and "d00.dat" in text and "0.841" in text
    assert "Quality claims" in text and "L3" in text


def test_table_example_reports_the_rates_and_the_claims():
    text = run("table_claims.py", "--no-task")
    assert "38.8%" in text and "95.2" in text
    assert "Quality claims" in text and "Algorithm 1" in text


def test_table_example_handles_a_table_without_clean_records():
    text = run("table_claims.py", "--table", "beers", "--model", "linear")
    assert "100.0%" in text and "delete" not in text.split("Quality claims")[0].split("Choice of a training version")[1]


def test_rule_example_scores_the_rules_on_the_recorded_runs():
    text = run("evaluate_rule.py")
    assert "550 groups of candidate versions, 8100 recorded runs" in text
    static = next(line for line in text.splitlines() if line.startswith("static rule")).split()
    task = next(line for line in text.splitlines() if line.startswith("task test, n=100")).split()
    assert static[-2:] == ["1.28", "17.37"] and task[-2:] == ["3.01", "18.26"]
    # the leaderboards of both READMEs print the same scores in the same order
    printed = [line.split()[-2:] for line in text.splitlines()[text.splitlines().index(next(l for l in text.splitlines() if l.startswith("rule"))) + 1:] if line.strip()]
    for readme in ("README.md", "README_zh.md"):
        lines = open(os.path.join(ROOT, readme), encoding="utf-8").read().split("`python examples/evaluate_rule.py`")[0].splitlines()
        rows = [[c.strip() for c in l.strip("|").split("|")][-2:] for l in lines if l.startswith("|") and l.count("|") == 5][-len(printed):]
        assert rows == printed, readme
    from examples.evaluate_rule import choose

    arms = {("keep", 0.0): {"val": {"100": 0.3}, "test": 0.7, "score": 0.6}}
    for outcome in ("test", "score"):
        with pytest.raises(KeyError):
            choose(lambda versions: versions[("keep", 0.0)][outcome], arms)
    assert choose(lambda versions: max(versions, key=lambda key: versions[key]["val"]["100"]), arms) == ("keep", 0.0)
    assert arms[("keep", 0.0)]["test"] == 0.7
