#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare frozen CHGNet and adapted MaterialMind hull predictions on held-out chemistries.

Materials screening often starts from a pretrained universal potential such as
CHGNet and asks whether a fitted correction improves accuracy on unseen
chemistries. MaterialMind bundles both predictions for its 3,072 WBM structures:
the frozen CHGNet hull distance and the adapted ExtraTrees residual estimate
with a calibrated interval. Archived WBM DFT references sit in a separate file.

This script scores both predictors on the 641 chemical-system-held-out test
structures against those references. It reports MAE, stability calls at the
0 eV/atom hull threshold (stable means <= 0), and empirical coverage of the
adapted 90% interval. Interval misses are split by whether the stability call
still agreed with the reference, matching the PaMnF6 case in the README.

Run from the repository root (requires only NumPy, not a full package install):

    python3 examples/wbm_holdout_stability_compare.py

References are historical DFT values on enumerated WBM candidates and
predictions come from the frozen release, so this is a retrospective comparison
on one fixed pool rather than a new benchmark run.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from materialmind.discovery import validate_partitions  # noqa: E402

DATA = ROOT / "materialmind" / "data"
PREDICTIONS = ROOT / "materialmind" / "artifacts" / "predictions.json"
THRESHOLD = 0.0  # eV/atom, signed distance to the fixed hull; stable <= 0
CASE = "wbm-5-6788"  # PaMnF6, the worked case in the README


def load_json(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def stability_scores(predicted, reference):
    """Accuracy, precision, recall, and call counts for the stability call."""
    called = predicted <= THRESHOLD
    stable = reference <= THRESHOLD
    true_positive = int(np.sum(called & stable))
    return {
        "accuracy": float(np.mean(called == stable)),
        "precision": true_positive / int(np.sum(called)) if called.any() else float("nan"),
        "recall": true_positive / int(np.sum(stable)),
        "called": int(np.sum(called)),
        "true_positive": true_positive,
    }


def main():
    candidates = load_json(DATA / "candidates.json")["candidates"]
    references = load_json(DATA / "oracle.json")
    predictions = {row["id"]: row for row in load_json(PREDICTIONS)["predictions"]}

    # Same partition checks the discovery audit uses, including chemical-system leakage.
    test = validate_partitions(candidates, references)["test"]
    ids = [row["id"] for row in test]
    missing = [key for key in ids if key not in predictions]
    if missing:
        raise SystemExit(f"{len(missing)} test structures have no saved prediction")

    formula = {row["id"]: row["formula"] for row in test}
    reference = np.array([references[key] for key in ids])
    frozen = np.array([predictions[key]["pretrained_hull"] for key in ids])
    adapted = np.array([predictions[key]["predicted_hull"] for key in ids])
    low = np.array([predictions[key]["interval_low"] for key in ids])
    high = np.array([predictions[key]["interval_high"] for key in ids])

    stable = reference <= THRESHOLD
    print(f"held-out test pool: {len(ids)} structures, {int(stable.sum())} stable by WBM DFT reference")
    print()
    print("predictor    MAE eV/atom  accuracy  precision  recall  called stable  found stable")
    for name, values in (("CHGNet", frozen), ("adapted", adapted)):
        s = stability_scores(values, reference)
        mae = float(np.mean(np.abs(values - reference)))
        print(
            f"{name:<11}  {mae:>11.4f}  {s['accuracy']:>8.3f}  {s['precision']:>9.3f}"
            f"  {s['recall']:>6.3f}  {s['called']:>13d}  {s['true_positive']:>13d}"
        )

    inside = (low <= reference) & (reference <= high)
    call_agrees = (adapted <= THRESHOLD) == stable
    missed = ~inside
    print()
    print(
        f"adapted interval: contains the reference for {int(inside.sum())} of {len(ids)}"
        f" ({inside.mean():.3f}), median width {np.median(high - low):.4f} eV/atom"
    )
    print(
        f"reference outside the interval: {int(missed.sum())},"
        f" of which stability call agreed {int(np.sum(missed & call_agrees))}"
        f" and disagreed {int(np.sum(missed & ~call_agrees))}"
    )

    if CASE in ids:
        i = ids.index(CASE)
        gap = reference[i] - high[i] if reference[i] > high[i] else low[i] - reference[i]
        where = "above" if reference[i] > high[i] else "below" if reference[i] < low[i] else "inside"
        print()
        print(f"{formula[CASE]} ({CASE}):")
        print(f"  adapted prediction {adapted[i]:.4f}, interval {low[i]:.4f} to {high[i]:.4f} eV/atom")
        if where == "inside":
            print(f"  WBM DFT reference {reference[i]:.4f} eV/atom, inside the interval")
        else:
            print(f"  WBM DFT reference {reference[i]:.4f} eV/atom, {gap:.4f} {where} the interval")
        if call_agrees[i]:
            side = "stable" if stable[i] else "unstable"
            print(f"  stability call agrees with the reference (both {side})")
        else:
            print("  stability call disagrees with the reference")


if __name__ == "__main__":
    main()
