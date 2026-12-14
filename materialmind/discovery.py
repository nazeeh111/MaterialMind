"""Read-only discovery accounting over fixed reference labels and JSON traces."""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

METHODS = ("random", "pretrained_greedy", "property_greedy", "uncertainty",
           "diversity", "gp_ei", "materialmind", "uncalibrated",
           "no_diversity", "no_cost", "no_online_update")

AXES = ("stable_at_budget", "stable_at_cost_budget")
ADAPTIVE = frozenset({"property_greedy", "uncertainty", "materialmind", "uncalibrated",
                      "no_diversity", "no_cost"})


def validate_partitions(candidates: list[dict], labels: dict[str, float]) -> dict[str, list[dict]]:
    ids = [r["id"] for r in candidates]
    if len(ids) != len(set(ids)):
        raise ValueError("Candidate IDs overlap")
    partitions = {s: sorted([r for r in candidates if r["split"] == s], key=lambda r: r["id"])
                  for s in ("train", "calibration", "development", "test")}
    if sum(map(len, partitions.values())) != len(candidates):
        raise ValueError("Unknown partition")
    if any(not records for records in partitions.values()):
        raise ValueError("All four partitions are required")
    for first, second in itertools.combinations(partitions, 2):
        a = {r["chemistry_group"] for r in partitions[first]}
        b = {r["chemistry_group"] for r in partitions[second]}
        if a & b:
            raise ValueError(f"Chemical-system leakage between {first} and {second}")
    if set(ids) - labels.keys():
        raise ValueError("Missing reference labels")
    # Check pool-label validity at reveal/analysis time. Dataset membership and
    # policy fitting do not inspect test reference values.
    return partitions


def bootstrap_mean_ci(values: list[float], seed: int = 42) -> dict:
    a = np.asarray(values, dtype=float)
    if not len(a):
        raise ValueError("Cannot summarize no observations")
    rng = np.random.default_rng(seed)
    means = rng.choice(a, size=(4000, len(a)), replace=True).mean(axis=1)
    return {"mean": float(a.mean()), "ci95": [float(x) for x in np.quantile(means, [.025, .975])]}


def discovery_counts(episodes: list[dict], budget: int) -> dict:
    """Discovery prefixes by method and axis. Each column is one paired seed."""
    grid = np.arange(1, budget + 1)
    counts = {}
    for method in METHODS:
        group = sorted((ep for ep in episodes if ep["method"] == method), key=lambda e: e["seed"])
        counts[method] = {}
        for axis, key in zip(AXES, ("step", "cumulative_cost"), strict=True):
            columns = []
            for episode in group:
                trace = episode["history"]
                eligible = np.searchsorted([r[key] for r in trace], grid, side="right")
                cumulative = np.array([0, *(r["cumulative_stable"] for r in trace)])
                columns.append(cumulative[eligible])
            counts[method][axis] = np.column_stack(columns)
    return counts


def paired_comparisons(counts: dict, budget: int) -> dict:
    target = counts["materialmind"]
    return {method: {axis: bootstrap_mean_ci(target[axis][budget - 1] - series[axis][budget - 1])
                     for axis in AXES}
            for method, series in counts.items() if method != "materialmind"}


def discovery_curves(counts: dict) -> tuple[list, list]:
    rows = ([], [])
    for method, series in counts.items():
        for axis, result in zip(AXES, rows, strict=True):
            for budget, values in enumerate(series[axis], 1):
                stats = bootstrap_mean_ci(values)
                result.append({"method": method, "budget": budget, "mean": stats["mean"],
                               "lower": stats["ci95"][0], "upper": stats["ci95"][1]})
    return rows


def _finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def check_policy(policy, budget, batch_size):
    weights = policy.get("weights")
    if (policy.get("test_labels_used") is not False
            or any(type(policy.get(k)) is not int or policy[k] != budget
                   for k in ("count_budget", "proxy_cost_budget"))
            or type(policy.get("batch_size")) is not int or policy["batch_size"] != batch_size
            or not _finite(policy.get("stable_threshold_ev_atom")) or policy["stable_threshold_ev_atom"] != 0
            or not isinstance(weights, dict) or set(weights) != {"cost_exponent", "exploration", "diversity"}
            or not all(_finite(w) for w in weights.values())):
        raise ValueError("Frozen policy protocol does not match this study")


def _check_metric(saved, expected, name):
    if (not isinstance(saved, dict) or not isinstance(saved.get("ci95"), list)
            or len(saved["ci95"]) != 2
            or not all(_finite(v) for v in [saved.get("mean"), *saved["ci95"]])):
        raise ValueError(f"Invalid summary metric: {name}")
    values = [float(saved["mean"]), *map(float, saved["ci95"])]
    if not np.allclose(values, [expected["mean"], *expected["ci95"]],
                       rtol=0, atol=1e-12):
        raise ValueError(f"Summary metric differs from reveal traces: {name}")


def _check_claims(summary, counts, budget):
    methods = summary.get("methods")
    if not isinstance(methods, dict) or set(methods) != set(METHODS):
        raise ValueError("Summary method coverage does not match protocol")
    for method, axes in counts.items():
        for key, series in axes.items():
            saved = methods[method].get(key) if isinstance(methods[method], dict) else None
            _check_metric(saved, bootstrap_mean_ci(series[-1]), f"{method}.{key}")
    pairs = summary.get("paired_materialmind_minus_baseline")
    expected = paired_comparisons(counts, budget)
    if not isinstance(pairs, dict) or set(pairs) != set(expected):
        raise ValueError("Incomplete paired comparisons")
    for method, axes in expected.items():
        for key, metric in axes.items():
            saved = pairs[method].get(key) if isinstance(pairs[method], dict) else None
            _check_metric(saved, metric, f"paired.{method}.{key}")
    for key, points in zip(("curves", "cost_curves"), discovery_curves(counts), strict=True):
        rows = summary.get(key)
        if not isinstance(rows, list) or len(rows) != len(points):
            raise ValueError(f"Incomplete {key} grid")
        for row, expected in zip(rows, points, strict=True):
            if (not isinstance(row, dict) or type(row.get("budget")) is not int
                    or any(row.get(field) != expected[field] for field in ("method", "budget"))):
                raise ValueError(f"Unexpected method or budget in {key}")
            _check_metric({"mean": row.get("mean"), "ci95": [row.get("lower"), row.get("upper")]},
                          {"mean": expected["mean"], "ci95": [expected["lower"], expected["upper"]]},
                          f"{key}.{row['method']}[{row['budget']}]")


def _check_batches(episode, pool_size, budget, batch_size):
    """The five shared starts are one batch. Only pool exhaustion cuts another short."""
    trace = episode["history"]
    n = len(trace)
    if n < 5 or n > pool_size or (n < pool_size and (n - 5) % batch_size):
        raise ValueError("Incomplete reveal batch before pool exhaustion")
    end = 5
    batches = 1
    while end < pool_size and (end < budget or trace[end - 1]["cumulative_cost"] < budget):
        end = min(end + batch_size, pool_size)
        if end > n:
            raise ValueError("Missing batch before meeting both budgets")
        batches += 1
    if end != n:
        raise ValueError("Extra reveal batch after both budgets were met")
    expected = batches if episode["method"] in ADAPTIVE else 1
    if type(episode.get("model_updates")) is not int or episode["model_updates"] != expected:
        raise ValueError("Model update count differs from the reveal schedule")


def _check_episodes(episodes, pool, labels, unit, budget, n_seeds, batch_size):
    if not isinstance(episodes, list) or len(episodes) != n_seeds * len(METHODS):
        raise ValueError("Incomplete method/seed matrix")
    by_id = {r["id"]: r for r in pool}
    initials = {seed: np.random.default_rng(seed).choice(list(by_id), 5, replace=False).tolist()
                for seed in range(n_seeds)}
    seen = set()
    for episode in episodes:
        seed, method, trace = episode["seed"], episode["method"], episode["history"]
        if (type(seed) is not int or seed not in initials or method not in METHODS
                or (method, seed) in seen):
            raise ValueError("Method/seed coverage does not match protocol")
        seen.add((method, seed))
        ids = [row["id"] for row in trace]
        if len(ids) != len(set(ids)) or not set(ids) <= by_id.keys():
            raise ValueError("Repeated evaluation or cross-partition selection")
        if ids[:5] != initials[seed]:
            raise ValueError("Initial IDs differ from the shared seeded selection")
        stable, raw, prior_total = 0, 0., 0.
        original = current = True
        for step, row in enumerate(trace, 1):
            truth = labels[row["id"]]
            if (type(row["step"]) is not int or row["step"] != step or not _finite(truth)
                    or not _finite(row["reference_hull"]) or row["reference_hull"] != truth
                    or row["stable"] is not bool(truth <= 0)):
                raise ValueError("Reveal trace differs from source reference")
            stable += int(truth <= 0)
            cost = by_id[row["id"]]["cost"]
            raw += cost
            prior_total += cost / unit
            # Require one consistent summation convention throughout a run.
            original &= row["cumulative_cost"] == prior_total
            current &= row["cumulative_cost"] == raw / unit
            if (type(row["cumulative_stable"]) is not int or row["cumulative_stable"] != stable
                    or not _finite(row["relative_cost"]) or row["relative_cost"] != cost / unit
                    or not _finite(row["cumulative_cost"])
                    or not (original or current)):
                raise ValueError("Cumulative budgets or discoveries are incorrect")
            if step <= 5:
                if row["reason"] != "shared random initialization" or row["score"] is not None:
                    raise ValueError("Invalid shared initialization reason or score")
            elif row["reason"] != method or not _finite(row["score"]):
                raise ValueError("Selection reason or score disagrees with episode method")
        # Check stopping against the attested sum before normalizing for plots.
        _check_batches(episode, len(pool), budget, batch_size)
        if not current:
            raw = 0.
            for row in trace:
                raw += by_id[row["id"]]["cost"]
                row["cumulative_cost"] = raw / unit


def _unique_object(pairs):
    d = dict(pairs)
    if len(d) != len(pairs):
        raise ValueError("Repeated JSON member in study")
    return d


def checked_study(candidates, labels, directory, *, budget=None, against="property_greedy"):
    """Verify JSON evidence only, without fitting, reading joblib or writing files."""
    directory = Path(directory)
    blobs = {name: (directory / name).read_bytes()
             for name in ("summary.json", "traces.json", "policy.json")}
    summary, traces, policy = (json.loads(blob, object_pairs_hook=_unique_object) for blob in blobs.values())
    hashes = {name: hashlib.sha256(blob).hexdigest() for name, blob in blobs.items()}
    data_hash = hashlib.sha256(json.dumps(candidates, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if data_hash != summary["dataset_sha256"]:
        raise ValueError("Candidate dataset hash does not match summary")
    if hashes["policy.json"] != summary["policy_sha256"]:
        raise ValueError("Frozen policy hash does not match summary")
    partitions = validate_partitions(candidates, labels)
    pool = partitions["test"]
    n_seeds, limit = summary["n_seeds"], summary["budget"]
    check_policy(policy, limit, summary["batch_size"])
    if (type(summary.get("schema_version")) is not int or summary["schema_version"] != 1
            or type(n_seeds) is not int or n_seeds < 2 or type(limit) is not int or not 5 <= limit <= len(pool)
            or type(summary["batch_size"]) is not int or summary["batch_size"] < 1
            or not _finite(summary["stable_threshold_ev_atom"]) or summary["stable_threshold_ev_atom"] != 0
            or summary["counts"] != {name: len(rows) for name, rows in partitions.items()}
            or type(summary["test_stable"]) is not int
            or summary["test_stable"] != sum(labels[r["id"]] <= 0 for r in pool)
            or summary["policy"] != policy["weights"]
            or not all(_finite(w) for w in summary["policy"].values())):
        raise ValueError("Study protocol differs from the frozen policy or source partitions")
    if budget is None:
        budget = limit
    if type(budget) is not int or not 1 <= budget <= limit:
        raise ValueError(f"Choose an inspection budget from 1 to {limit}")
    if against not in METHODS or against == "materialmind":
        raise ValueError("Choose a baseline from " + ", ".join(m for m in METHODS if m != "materialmind"))
    unit = float(np.median([r["cost"] for r in partitions["train"]]))
    episodes = traces["episodes"]
    _check_episodes(episodes, pool, labels, unit, limit, n_seeds, summary["batch_size"])
    counts = discovery_counts(episodes, limit)
    _check_claims(summary, counts, limit)
    delta = paired_comparisons(counts, budget)[against]
    references = json.dumps(labels, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    receipt = {
        "passed": True, "dataset_sha256": data_hash, "policy_sha256": hashes["policy.json"],
        "reference_sha256": hashlib.sha256(references).hexdigest(),
        "files_sha256": hashes, "methods": len(METHODS), "n_seeds": n_seeds,
        "episodes": len(episodes), "reveals": sum(len(ep["history"]) for ep in episodes),
        "curve_points": 2 * limit * len(METHODS), "paired_intervals": 2 * (len(METHODS) - 1),
        "training_median": unit, "budget": budget, "against": against,
        "comparison": {key: {method: float(counts[method][key][budget - 1].mean())
                             for method in ("materialmind", against)}
                       | {"paired_difference": delta[key]} for key in AXES},
        "scope": "Recorded WBM discoveries and proxy costs. Paired 95% bootstrap over shared seeds on one fixed pool. "
                 "No policy rerun, model or calibration verification, new DFT or population inference."}
    return summary, episodes, partitions, receipt
