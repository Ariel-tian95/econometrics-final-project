"""E12 hidden-quality model with action history.

This module preserves the likelihood and transition logic of the original
E12 experiment:

    q_0 ~ N(0, 1)
    a_2 ~ MNL(alpha_2 + theta_2 * q_0), base action 0
    q_1 = q_0 + max(0, mu_a2 + eps), a2 = 1,2,3; q_1 = q_0 if a2 = 0
    a_3 ~ MNL(alpha_3 + theta_3 * q_1 + history * 1{a_2 > 0}), base action 0
    q_2 = q_1 + max(0, mu_a3 + eps), a3 = 1,2,3; q_2 = q_1 if a3 = 0
    winner = argmax_i q_2i, with uniform tie-breaking.

The original E12 code used NumPy and a finite-difference path gradient; this
module keeps the same grid, transitions, quadrature and likelihood.  The
E16 fine-grid report and the E18 recovery use a PyTorch implementation of the
same model; ``src/recovery.py`` preserves that implementation.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize
from scipy.special import ndtr, softmax

NAMES_BASE = [
    "alpha2_R", "alpha2_V", "alpha2_B",
    "theta2_R", "theta2_V", "theta2_B",
    "alpha3_R", "alpha3_V", "alpha3_B",
    "theta3_R", "theta3_V", "theta3_B",
    "mu_R", "mu_V", "mu_B",
    "history",
]
NAMES_SHARED = [
    "alpha2_R", "alpha2_V", "alpha2_B",
    "theta2_R", "theta2_V", "theta2_B",
    "alpha3_R", "alpha3_V", "alpha3_B",
    "theta3_shared",
    "mu_R", "mu_V", "mu_B",
    "history",
]
NAMES_SHIFT = NAMES_BASE + ["mu_late_shift"]

DATA_SHA256 = "4bc1c942dd760d07d793eb7f0547a34d9ed382d8a933cdd521cc429a0d894aa0"


def _check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def decode_actions(frame: pd.DataFrame, stage: int) -> np.ndarray:
    """Decode the three mutually exclusive action dummies into 0..3."""
    cols = [f"{name}{stage}" for name in ("redesign", "revise", "do-both")]
    flags = frame[cols]
    _check(flags.isin([0, 1]).all().all(), f"stage {stage} action flags not binary")
    _check((flags.sum(axis=1) <= 1).all(), f"stage {stage} action flags overlap")
    return flags.to_numpy(dtype=np.int64) @ np.arange(1, 4)


def load_data(path: str | Path, expected_sha256: str = DATA_SHA256):
    """Read the workbook and build path counts and observed winner paths.

    Returns ``(frame, contest_ids, counts, winner_paths, sha256)``.
    ``counts[c, h]`` is the number of players in contest c with path h.
    """
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected_sha256 is not None:
        _check(digest == expected_sha256, "input workbook SHA256 differs from the frozen data")

    frame = pd.read_excel(path, sheet_name="1", engine="openpyxl")
    _check(frame.shape == (13917, 12), f"unexpected data shape: {frame.shape}")
    _check(not frame.isna().any().any(), "missing values in data")
    _check(not frame.duplicated(["contest_id", "solver_id"]).any(), "duplicate contest-solver rows")
    _check(frame["winner"].isin([0, 1]).all(), "winner is not 0/1")
    _check(frame["event"].eq(0).all(), "event field is not all zero")

    frame = frame.copy()
    frame["A2"] = decode_actions(frame, 2)
    frame["A3"] = decode_actions(frame, 3)
    frame["path"] = 4 * frame["A2"] + frame["A3"]

    sizes = frame.groupby("contest_id").size()
    _check(sizes.max() <= 10, "contest size exceeds 10")
    _check(sizes.min() >= 4, "contest size below 4")
    _check(frame["winner"].groupby(frame["contest_id"]).sum().eq(1).all(), "each contest must have one winner")
    _check(
        np.array_equal(
            frame.sort_values(["contest_id", "contest_obs"])["contest_obs"].to_numpy(),
            np.concatenate([np.arange(1, k + 1) for k in sizes.to_numpy()]),
        ),
        "contest_obs sequence is not 1..n within contest",
    )

    # The original E12 code used pd.crosstab(...).values.  All 16 paths are
    # present in this data; reindexing makes the 16-column assumption explicit
    # without changing the values or contest order.
    ctab = pd.crosstab(frame["contest_id"], frame["path"]).reindex(columns=range(16), fill_value=0)
    counts = ctab.to_numpy(dtype=np.float64)
    contest_ids = ctab.index.to_numpy()
    winner_paths = (
        frame.loc[frame["winner"] == 1]
        .sort_values("contest_id")["path"]
        .to_numpy(dtype=np.int64)
    )
    _check(len(winner_paths) == len(contest_ids), "winner path count differs from contest count")
    _check(np.array_equal(counts.sum(axis=1), sizes.to_numpy()), "path counts do not match contest sizes")
    return frame, contest_ids, counts, winner_paths, digest


def load_e16_fine_grid_report(path: str | Path):
    """Load the E16 report and return its final 0.125-grid best parameter vector."""
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    runs = report["runs"]
    _check(len(runs) > 0, "E16 report contains no runs")
    _check(abs(runs[-1]["step"] - 0.125) < 1e-12, "last E16 run is not the 0.125 grid")
    return np.asarray(runs[-1]["best"]["x"], dtype=np.float64), report


def _legendre5():
    nodes, weights = leggauss(5)
    return nodes, weights / 2.0


class E12Model:
    """Grid-based likelihood for the E12 model.

    ``mode`` is one of ``base`` (16 parameters), ``shared`` (14 parameters,
    the three late quality slopes are equal) or ``shift`` (17 parameters,
    an additional common late-stage quality-increment shift).
    """

    def __init__(self, h: float, counts: np.ndarray, winners: np.ndarray):
        self.h = float(h)
        self.g = np.arange(-7.0, 28.0 + h / 2.0, h, dtype=np.float64)
        self.initial = ndtr(self.g + h / 2.0) - ndtr(self.g - h / 2.0)
        self.initial = self.initial / self.initial.sum()
        self.delta = self.g[None, :] - self.g[:, None]
        self.eye = np.eye(len(self.g), dtype=np.float64)
        self.nodes, self.weights = _legendre5()
        self.counts = np.asarray(counts, dtype=np.float64)
        self.winners = np.asarray(winners, dtype=np.int64)
        self.opp = self.counts - np.eye(16, dtype=np.float64)[self.winners]

    def trans(self, mu: np.ndarray) -> np.ndarray:
        """Transition matrices for actions 0..3 on the quality grid.

        For a non-zero action, dq = max(0, mu_a + eps), eps ~ N(0, 1).
        The dq = 0 bin contains the entire left-censored mass below h/2,
        including Phi(-mu_a).  The remaining upper tail is assigned to the
        last grid point.  Action 0 has the identity transition.
        """
        mu = np.asarray(mu, dtype=np.float64)
        z = (self.g + 7.0)[None, :] + self.h / 2.0 - mu[:, None]
        p = np.diff(ndtr(z), prepend=0.0, axis=1)
        t = p[:, np.maximum(0, np.rint(self.delta / self.h).astype(int))] * (self.delta >= 0)
        t[:, :, -1] += np.maximum(0.0, 1.0 - t.sum(axis=2))
        return np.concatenate([self.eye[None, :, :], t], axis=0)

    def _expand(self, v: np.ndarray, mode: str) -> np.ndarray:
        v = np.asarray(v, dtype=np.float64)
        if mode == "base":
            _check(len(v) == 16, "base mode needs 16 parameters")
            return v
        if mode == "shared":
            _check(len(v) == 14, "shared mode needs 14 parameters")
            return np.r_[v[:9], np.repeat(v[9], 3), v[10:]]
        if mode == "shift":
            _check(len(v) == 17, "shift mode needs 17 parameters")
            return v
        raise ValueError(f"unknown mode: {mode}")

    def action_probs(self, v: np.ndarray, mode: str = "base"):
        """Return mid-stage and late-stage choice probabilities.

        ``a`` has shape (4, G).  ``b`` has shape (4, 4, G) indexed by
        (mid action, late action, quality).  Rows of ``a`` sum to one over
        actions and rows of ``b`` sum to one over late actions.
        """
        x = self._expand(v, mode)
        a = softmax(
            np.vstack([np.zeros_like(self.g), x[:3, None] + x[3:6, None] * self.g]),
            axis=0,
        )
        b = softmax(
            np.concatenate(
                [
                    np.zeros((4, 1, len(self.g))),
                    x[None, 6:9, None]
                    + x[None, 9:12, None] * self.g
                    + x[15] * np.array([0.0, 1.0, 1.0, 1.0])[:, None, None],
                ],
                axis=1,
            ),
            axis=1,
        )
        return a, b

    def paths(self, v: np.ndarray, mode: str = "base") -> np.ndarray:
        """Return the joint path/final-quality mass matrix, shape (16, G)."""
        x = self._expand(v, mode)
        a, b = self.action_probs(v, mode)
        t = self.trans(x[12:15])
        u = self.trans(x[12:15] + x[16]) if mode == "shift" else t
        after2 = np.einsum("ak,akl->al", a * self.initial, t, optimize=True)
        joint = np.einsum("ak,abk,bkl->abl", after2, b, u, optimize=True).reshape(16, -1)
        return joint

    def calc(self, j: np.ndarray, idx: np.ndarray, grad: bool = False):
        """Contest-level action and winner NLL, optionally with dL/dj.

        ``j`` is the 16 x G joint path/quality mass from ``paths``.  The
        winner term uses a common Uniform(0,1) tie-breaking variable and
        5-point Gauss-Legendre quadrature.  Because the product over at most
        nine opponents is a polynomial of degree <= 9 in that variable, the
        five-point rule is exact for this tie-breaking integral.
        """
        m = j.sum(axis=1)
        p = j / m[:, None]
        f = np.maximum(
            1e-100,
            p.cumsum(axis=1)[:, None, :] + (self.nodes[None, :, None] - 1.0) * p[:, None, :] / 2.0,
        )
        o = self.opp[idx]
        y = self.winners[idx]
        n = len(y)
        z = (
            np.exp(o @ np.log(f).reshape(16, -1)).reshape(n, len(self.nodes), -1)
            * self.weights[None, :, None]
        )
        prob = (z.sum(axis=1) * p[y]).sum(axis=1)
        losses = np.stack([-self.counts[idx] @ np.log(m), -np.log(prob)], axis=1)
        if not grad:
            return losses

        z = z / (prob[:, None, None] * n)
        dp = np.eye(16)[y].T @ z.sum(axis=1)
        df = (o.T @ (z * p[y, None, :]).reshape(n, -1)).reshape(f.shape) / f
        dp += (
            np.cumsum(df.sum(axis=1)[:, ::-1], axis=1)[:, ::-1]
            + (df * (self.nodes[None, :, None] - 1.0) / 2.0).sum(axis=1)
        )
        return losses.sum() / n, -(dp - (dp * p).sum(axis=1)[:, None] + self.counts[idx].mean(axis=0)[:, None]) / m[:, None]

    def winner_probability(self, j: np.ndarray, counts: np.ndarray, winner_paths: np.ndarray) -> np.ndarray:
        """Probability that the focal player with ``winner_paths`` wins.

        This is the same winner term used in ``calc`` but accepts per-contest
        path counts and focal paths, which is needed for probability-sum checks.
        """
        m = j.sum(axis=1)
        p = j / m[:, None]
        f = np.maximum(
            1e-100,
            p.cumsum(axis=1)[:, None, :] + (self.nodes[None, :, None] - 1.0) * p[:, None, :] / 2.0,
        )
        o = counts - np.eye(16)[winner_paths]
        z = (
            np.exp(o @ np.log(f).reshape(16, -1)).reshape(len(winner_paths), len(self.nodes), -1)
            * self.weights[None, :, None]
        )
        return (z.sum(axis=1) * p[winner_paths]).sum(axis=1)


def fit(model: E12Model, mode: str, start: np.ndarray, idx: np.ndarray, maxiter: int = 450, maxfun: int = 100000):
    """Fit one mode with the original E12 L-BFGS-B path-gradient scheme."""
    start = np.asarray(start, dtype=np.float64)

    def objective(x):
        j = model.paths(x, mode)
        loss, a = model.calc(j, idx, grad=True)
        # Chain rule: a is the analytic derivative with respect to the path
        # masses j; the derivative of j with respect to each parameter is
        # obtained by the same small finite difference as in E12.
        grad = np.array(
            [np.sum(a * (model.paths(x + e, mode) - j)) / 1e-6 for e in np.eye(len(x)) * 1e-6]
        )
        return loss, grad

    return minimize(
        objective,
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=[(-8.0, 8.0)] * len(start),
        options={"ftol": 1e-12, "gtol": 1e-6, "maxiter": maxiter, "maxfun": maxfun},
    )


def metrics(model: E12Model, x: np.ndarray, idx: np.ndarray, mode: str = "base"):
    """Action, winner and joint NLL per contest for a supplied index set."""
    losses = model.calc(model.paths(x, mode), idx)
    return {
        "joint_nll": float(losses.sum(axis=1).mean()),
        "action_nll": float(losses[:, 0].mean()),
        "winner_nll": float(losses[:, 1].mean()),
    }
