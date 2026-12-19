"""Probability/data checks and metric helpers for the E12 model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from model import E12Model, load_data, load_e16_fine_grid_report


def probability_checks(model: E12Model, x: np.ndarray, mode: str = "base", max_contests: int | None = None):
    """Check strategy probabilities, tie-aware winner probabilities and path mass.

    * mid choice probabilities sum to one for every grid point;
    * late choice probabilities sum to one for every (mid action, grid point);
    * the 16xG path/quality mass sums to one for every player;
    * for every contest, sum_h c_ch * P(observed player of path h wins) = 1.
    """
    a, b = model.action_probs(x, mode)
    j = model.paths(x, mode)

    mid_err = float(np.max(np.abs(a.sum(axis=0) - 1.0)))
    late_err = float(np.max(np.abs(b.sum(axis=1) - 1.0)))
    path_err = float(abs(j.sum() - 1.0))

    counts = model.counts
    if max_contests is not None:
        counts = counts[:max_contests]
    total = np.zeros(len(counts), dtype=np.float64)
    for h in range(16):
        mask = counts[:, h] > 0
        if not np.any(mask):
            continue
        focal = np.full(int(mask.sum()), h, dtype=np.int64)
        p_win = model.winner_probability(j, counts[mask], focal)
        total[mask] += p_win * counts[mask, h]
    winner_err = float(np.max(np.abs(total - 1.0)))

    return {
        "mid_strategy_sum_max_error": mid_err,
        "late_strategy_sum_max_error": late_err,
        "path_mass_sum_error": path_err,
        "winner_sum_max_error": winner_err,
        "contests_checked": int(len(counts)),
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Check E12 data and probability identities.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--e16-report", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    frame, ids, counts, winners, sha = load_data(args.data)
    x, report = load_e16_fine_grid_report(args.e16_report)
    model = E12Model(0.125, counts, winners)
    checks = probability_checks(model, x, "base")
    out = {
        "data_sha256": sha,
        "rows": len(frame),
        "contests": len(ids),
        "unique_solvers": int(frame["solver_id"].nunique()),
        "e16_fine_grid_loss": float(report["runs"][-1]["best"]["loss"]),
        "checks": checks,
    }
    text = json.dumps(out, ensure_ascii=False, indent=2)
    print(text)
    if args.out is not None:
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
