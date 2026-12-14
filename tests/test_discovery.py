"""Check the installed discovery workflow against the released experiment."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

from materialmind import cli
from materialmind.discovery import checked_study
from materialmind.server import ROOT, load_dataset


@pytest.fixture
def study(tmp_path):
    for name in ("summary.json", "policy.json", "traces.json"):
        shutil.copyfile(ROOT / "artifacts" / name, tmp_path / name)
    return tmp_path


def digests(path):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in path.iterdir()}


def test_installed_audit_runs_on_three_json_files_and_matches_direct_paired_analysis(study, monkeypatch, capsys):
    before = digests(study)
    monkeypatch.setattr(sys, "argv", ["materialmind", "audit", str(study), "--budget", "18", "--against", "gp_ei"])
    cli.main()
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["files_sha256"] == before == digests(study)
    assert (receipt["episodes"], receipt["reveals"]) == (110, 4455)
    assert (receipt["curve_points"], receipt["paired_intervals"]) == (880, 20)
    episodes = json.loads((study / "traces.json").read_text())["episodes"]
    for field, dimension in (("stable_at_cost_budget", "cumulative_cost"), ("stable_at_budget", "step")):
        found = {(e["seed"], e["method"]): sum(r["stable"] for r in e["history"] if r[dimension] <= 18)
                 for e in episodes}
        differences = [found[seed, "materialmind"] - found[seed, "gp_ei"] for seed in range(10)]
        paired = receipt["comparison"][field]["paired_difference"]
        assert paired["mean"] == np.mean(differences)
        indices = np.random.default_rng(42).integers(0, 10, (4000, 10))
        draws = np.asarray(differences)[indices].mean(axis=1)
        assert paired["ci95"] == pytest.approx(np.percentile(draws, [2.5, 97.5]))


@pytest.mark.parametrize("path,mutate,reason", [
    ("summary", lambda s: s["cost_curves"][170].update(mean=48), "cost_curves"),
    ("summary", lambda s: s["curves"][10].update(upper=True), "curves"),
    ("summary", lambda s: s["curves"].pop(), "Incomplete curves"),
    ("summary", lambda s: s["cost_curves"][0].update(budget=2), "Unexpected method or budget"),
    ("summary", lambda s: s["policy"].update(exploration=1.1), "protocol"),
    ("summary", lambda s: s["paired_materialmind_minus_baseline"]["property_greedy"]
     ["stable_at_budget"].update(mean=90), "paired.property_greedy"),
    ("summary", lambda s: s["paired_materialmind_minus_baseline"]["gp_ei"]
     ["stable_at_cost_budget"].update(ci95=[0, 400]), "paired.gp_ei"),
    ("traces", lambda s: s["episodes"][0]["history"][0].update(relative_cost=99), "budgets"),
    ("traces", lambda s: s["episodes"][0]["history"][0].update(step=True), "reference"),
    ("traces", lambda s: s["episodes"][0]["history"][0].update(stable=0), "reference"),
    ("traces", lambda s: s["episodes"][0].update(seed=False), "seed"),
])
def test_corrupt_discovery_evidence_is_refused_without_writes(study, path, mutate, reason):
    file = study / (path + ".json")
    data = json.loads(file.read_text())
    mutate(data)
    file.write_text(json.dumps(data))
    before = digests(study)
    candidates, labels = load_dataset()
    with pytest.raises(ValueError, match=reason):
        checked_study(candidates["candidates"], labels, study)
    assert digests(study) == before


def test_audit_refuses_missing_files_and_invalid_budget(study, monkeypatch, capsys):
    for args in ([str(study / "missing")], [str(study), "--budget", "41"]):
        monkeypatch.setattr(sys, "argv", ["materialmind", "audit", *args])
        with pytest.raises(SystemExit) as exc:
            cli.main()
        assert exc.value.code == 2
        result = capsys.readouterr()
        assert not result.out and "Discovery audit failed" in result.err


def test_study_and_export_never_replace_prior_work(study, monkeypatch):
    before = digests(study)
    for command in (["report", "--out", str(study / "summary.json")],
                    ["benchmark", "--out", str(study)]):
        monkeypatch.setattr(sys, "argv", ["materialmind", *command])
        with pytest.raises(SystemExit) as exc:
            cli.main()
        assert exc.value.code == 2
    assert digests(study) == before


def test_old_rounded_cost_at_the_exact_budget_remains_eligible(study):
    from fractions import Fraction
    from materialmind.discovery import discovery_counts

    candidates, labels = load_dataset()
    _, checked, _, _ = checked_study(candidates["candidates"], labels, study)
    released = json.loads((study / "traces.json").read_text())["episodes"]

    def boundary(episodes):
        return next(ep for ep in episodes if ep["method"] == "uncertainty" and ep["seed"] == 3)["history"]

    original = boundary(released)
    i = next(i for i, row in enumerate(original) if row["id"] == "wbm-2-33867")
    raw = {row["id"]: Fraction(row["cost"]) for row in candidates["candidates"]}
    assert sum(raw[row["id"]] for row in original[:i+1]) / Fraction(9, 8) == 34
    assert original[i]["cumulative_cost"] > 34
    current = boundary(checked)
    assert current[i]["cumulative_cost"] == 34
    # That actual reveal is unstable. Make a one-hit counterfactual to
    # distinguish inclusive and exclusive eligibility in the curve logic.
    for j, row in enumerate(current):
        row["cumulative_stable"] = int(j >= i)
    prefix = discovery_counts(checked, 34)["uncertainty"]["stable_at_cost_budget"]
    assert tuple(prefix[-2:, 3]) == (0, 1)


def test_whole_batches_stop_at_first_finish_or_pool_exhaustion():
    from materialmind.discovery import _check_batches

    def check(costs, pool, budget, batch, updates, method="uncertainty"):
        episode = {"method": method, "model_updates": updates,
                   "history": [{"cumulative_cost": x} for x in costs]}
        _check_batches(episode, pool, budget, batch)

    check(range(1, 9), pool=15, budget=7, batch=3, updates=2)
    check(range(1, 11), pool=10, budget=9, batch=3, updates=3)  # 5 + 3 + 2
    check(range(1, 11), pool=10, budget=9, batch=3, updates=1, method="gp_ei")
    # Count five is reached, but the original sum of ratios falls just short.
    check([1, 2, 3, 4, 4.999999999999999, 6, 7, 8], 12, 5, 3, 2)
    with pytest.raises(ValueError, match="Extra"):
        check(range(1, 12), 20, 8, 3, 3)
    with pytest.raises(ValueError, match="Missing"):
        check(range(1, 9), 20, 9, 3, 2)
    with pytest.raises(ValueError, match="Incomplete"):
        check(range(1, 11), 20, 9, 3, 3)
    with pytest.raises(ValueError, match="update"):
        check(range(1, 9), 20, 7, 3, 0)


@pytest.mark.parametrize("change,reason", [
    (lambda episode: episode["history"].pop(), "Incomplete reveal batch"),
    (lambda episode: episode["history"][8].update(reason="random"), "Selection reason"),
    (lambda episode: episode.update(model_updates=0), "Model update count"),
])
def test_archived_trace_must_include_the_entire_last_batch(study, change, reason):
    path = study / "traces.json"
    traces = json.loads(path.read_bytes())
    episode = next(e for e in traces["episodes"] if e["method"] == "uncertainty" and e["seed"] == 6)
    assert episode["history"][-1]["id"] == "wbm-2-13582"
    change(episode)
    path.write_text(json.dumps(traces))
    before = digests(study)
    payload, oracle = load_dataset()
    with pytest.raises(ValueError, match=reason):
        checked_study(payload["candidates"], oracle, study)
    assert before == digests(study)


def test_incompatible_model_runtime_refuses_before_deserialization(study, monkeypatch):
    from materialmind import benchmark
    import tomllib

    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    assert "scikit-learn==1.9.1" in project["project"]["dependencies"]
    before = digests(study)
    monkeypatch.setattr(benchmark.sklearn, "__version__", "1.10.0")
    monkeypatch.setattr(benchmark.joblib, "load", lambda *_: pytest.fail("opened incompatible model"))
    payload, oracle = load_dataset()
    with pytest.raises(ValueError, match="scikit-learn==1.9.1"):
        benchmark.audit_results(payload["candidates"], oracle, study)
    assert before == digests(study)
