"""Re-run the E12 base/shared/shift comparison.

The estimation sequence is the same as ``input_E12/experiment.py``:

* split contests by ``default_rng(42).permutation``: first 1600 train,
  last 400 validation;
* fit base (16), shared (14) and shift (17) on the 1600 training contests
  with grid 0.25;
* evaluate validation metrics at grid 0.125;
* fit the same three models on all 2000 contests at grid 0.25, then refine
  at grid 0.125 (the E16 fine-grid result);
* report action, winner and joint NLL per contest.

The main parameter result remains the E16 0.125-grid estimate stored in
``results/E16_fine_grid_report.json``.  This script's output is a separate
re-run record and is compared with ``E12_final.log`` in the experiment notes.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from model import E12Model, NAMES_BASE, NAMES_SHARED, NAMES_SHIFT, fit, load_data, load_e16_fine_grid_report
from evaluate import probability_checks

MODES = ("base", "shared", "shift")


def start_vector(base, mode):
    if mode == "shared":
        return np.r_[base[:10], base[12:]]
    if mode == "shift":
        return np.r_[base, 0.0]
    return base.copy()


def training_start(mode):
    return np.r_[
        np.full(3, -1.0),
        np.zeros(3),
        np.full(3, -0.6),
        np.zeros(1 if mode == "shared" else 3),
        np.full(3, 0.5),
        0.7,
        np.zeros(int(mode == "shift")),
    ]


def names_for(mode):
    return {"base": NAMES_BASE, "shared": NAMES_SHARED, "shift": NAMES_SHIFT}[mode]


def main():
    parser = argparse.ArgumentParser(description="Re-run E12 base/shared/shift estimates.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--e16-report", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--maxiter", type=int, default=450)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    frame, contest_ids, counts, winners, sha = load_data(args.data)
    base, report = load_e16_fine_grid_report(args.e16_report)
    print("data", len(frame), "rows", len(contest_ids), "contests", "sha", sha, flush=True)

    # Split exactly as the original E12 experiment.
    tr, va = np.split(np.random.default_rng(42).permutation(len(counts)), [1600])
    allid = np.arange(len(counts))
    m25 = E12Model(0.25, counts, winners)
    m125 = E12Model(0.125, counts, winners)

    rows = []
    params = []
    started = time.time()
    for split_name, idx in (("train_validation", tr), ("full_sample", allid)):
        group = {}
        for mode in MODES:
            x = start_vector(base, mode)
            if split_name == "train_validation":
                x = training_start(mode)
            x = np.asarray(x, dtype=np.float64)
            fit_model = m25
            t0 = time.time()
            res = fit(fit_model, mode, x, idx, maxiter=args.maxiter)
            if split_name == "full_sample":
                # The original code refits the full sample once on the fine grid.
                res = fit(m125, mode, res.x, idx, maxiter=args.maxiter)
            seconds = time.time() - t0
            eval_idx = va if split_name == "train_validation" else allid
            met = m125.calc(m125.paths(res.x, mode), eval_idx)
            action_nll = float(met[:, 0].mean())
            winner_nll = float(met[:, 1].mean())
            joint_nll = float(met.sum(axis=1).mean())
            group[mode] = met
            row = {
                "split": split_name,
                "mode": mode,
                "n_params": len(res.x),
                "train_grid": 0.25,
                "eval_grid": 0.125,
                "converged": bool(res.success),
                "message": str(res.message),
                "iterations": int(res.nit),
                "evaluations": int(res.nfev),
                "seconds": float(seconds),
                "train_joint_nll": float(res.fun),
                "max_abs_jac": float(np.max(np.abs(res.jac))) if res.jac is not None else float("nan"),
                "action_nll": action_nll,
                "winner_nll": winner_nll,
                "joint_nll": joint_nll,
                "diff_vs_base": float("nan"),
                "se_diff_vs_base": float("nan"),
            }
            if mode == "base":
                ref = met
                row["diff_vs_base"] = 0.0
                row["se_diff_vs_base"] = 0.0
            else:
                diff = (met - ref).sum(axis=1)
                row["diff_vs_base"] = float(diff.mean())
                row["se_diff_vs_base"] = float(diff.std(ddof=1) / np.sqrt(len(diff)))
            rows.append(row)
            for name, value in zip([*names_for(mode), "objective"], [*res.x, res.fun]):
                params.append(
                    {
                        "split": split_name,
                        "mode": mode,
                        "parameter": name,
                        "estimate": float(value),
                        "grid": 0.125,
                        "n_params": len(res.x),
                    }
                )
            print(
                split_name,
                mode,
                "conv", res.success,
                "joint_eval", round(joint_nll, 9),
                "action", round(action_nll, 8),
                "winner", round(winner_nll, 8),
                "seconds", round(seconds, 1),
                "grad", format(float(np.max(np.abs(res.jac))), ".3e"),
                flush=True,
            )
            if split_name == "full_sample":
                checks = probability_checks(m125, res.x, mode)
                print(split_name, mode, "probability_checks", checks, flush=True)
                rows[-1]["probability_checks"] = checks

    comparison = pd.DataFrame(rows)
    comparison.to_csv(args.out / "E12_复跑_模型对比.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(params).to_csv(args.out / "E12_复跑_参数估计.csv", index=False, encoding="utf-8-sig")
    payload = {
        "data_sha256": sha,
        "rows": len(frame),
        "contests": len(contest_ids),
        "split_seed": 42,
        "train_contests": 1600,
        "validation_contests": 400,
        "train_grid": 0.25,
        "evaluation_grid": 0.125,
        "e16_fine_grid_loss": float(report["runs"][-1]["best"]["loss"]),
        "rows_detail": rows,
        "elapsed_seconds": float(time.time() - started),
    }
    (args.out / "E12_复跑_结果.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", args.out / "E12_复跑_模型对比.csv", flush=True)


if __name__ == "__main__":
    main()
