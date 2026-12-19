"""Compare prior-averaged predictions with selection-adjusted E12 predictions."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from train import OUT, Experiment, MODES, data, names_for

COLUMNS = ["a2_logloss", "a2_acc", "a3_logloss", "a3_acc",
           "win_logloss", "win_brier", "win_top1"]


def scores(frame, p, a2=None, a3=None):
    y = frame.winner.to_numpy()
    ci = frame.ci.to_numpy()
    np.testing.assert_allclose(pd.Series(p).groupby(ci).sum(), 1, atol=1e-10, rtol=0)
    if np.any(p < 0):
        raise ValueError("Negative probability")
    # First maximum within each contest in original workbook row order.
    pick = pd.Series(p).groupby(ci).idxmax().to_numpy()
    row = dict(win_logloss=-np.log(p[y == 1] + 1e-12).mean(),
               win_brier=((p - y)**2).sum() / len(pick), win_top1=y[pick].mean())
    for stage, probs in ((2, a2), (3, a3)):
        if probs is None:
            continue
        np.testing.assert_allclose(probs.sum(axis=1), 1, atol=1e-10, rtol=0)
        actual = frame[f"A{stage}"].to_numpy()
        row[f"a{stage}_logloss"] = -np.log(probs[np.arange(len(y)), actual] + 1e-12).mean()
        row[f"a{stage}_acc"] = (probs.argmax(axis=1) == actual).mean()
    return row


def m1(df):
    # Conditional logit with any action at each stage.
    X = (df[["A2", "A3"]].to_numpy() > 0).astype(float)
    tr = df.split.eq("train").to_numpy()
    y = df.winner.to_numpy()
    ci = df.ci.to_numpy()

    def predict(beta):
        e = np.exp(X @ beta)
        return e / np.bincount(ci, weights=e)[ci]

    def objective(beta):
        p = predict(beta)
        return -np.log(p[tr & (y == 1)]).sum(), X[tr].T @ (p - y)[tr]

    res = minimize(objective, np.zeros(2), jac=True, method="BFGS")
    if np.abs(res.jac).max() > 1e-4:
        raise ValueError(res.message)
    return predict(res.x)


def predictions(m, v, mode, method, frame):
    mid = frame.A2.to_numpy()
    a, b = m.action_probs(v, mode)
    p2 = np.broadcast_to(a @ m.initial, (len(frame), 4))
    if method == "prior":
        # Apply observed actions to quality, without likelihood weighting.
        x = m._expand(v, mode)
        t = m.trans(x[12:15])
        u = m.trans(x[12:15] + x[16]) if mode == "shift" else t
        q1 = np.einsum("i,aij->aj", m.initial, t)
        p3 = np.einsum("aj,abj->ab", q1, b)[mid]
        mass = np.einsum("aj,bjk->abk", q1, u).reshape(16, -1)
    else:
        mass = m.paths(v, mode)
        path_probs = mass.sum(axis=1).reshape(4, 4)
        p3 = (path_probs / path_probs.sum(axis=1, keepdims=True))[mid]
    ci, path = frame.ci.to_numpy(), frame.path.to_numpy()
    # Evaluate each unique (contest, path) once so identical paths tie exactly.
    unique, inverse = np.unique(16 * ci + path, return_inverse=True)
    pw = np.empty(len(unique))
    for i in range(0, len(unique), 256):
        batch = unique[i:i+256]
        pw[i:i+256] = m.winner_probability(mass, m.counts[batch // 16], batch % 16)
    return pw[inverse], p2, p3


def main():
    df, split, counts, winners, _ = data()
    pd.testing.assert_frame_equal(pd.read_csv(OUT / "split.csv"), split, check_dtype=False)
    params = pd.read_csv(OUT / "parameters.csv", float_precision="round_trip")
    m = Experiment(0.125, counts, winners)
    rows, losses = [], []
    df["m1"] = m1(df)
    for subset in ("val", "test"):
        f = df[df.split == subset]
        idx = f.ci.unique()
        sizes = counts[idx].sum(axis=1)
        random = [np.log(4), .25, np.log(4), .25, np.log(sizes).mean(),
                  (1 - 1/sizes).mean(), (1/sizes).mean()]
        rows.append(dict(split=subset, model="uniform", method="expected", **dict(zip(COLUMNS, random))))
        baseline = scores(f, f.m1.to_numpy())
        expected = [1.6832, .7867, .2625] if subset == "val" else [1.7593, .8086, .235]
        np.testing.assert_allclose(list(baseline.values()), expected, atol=5.1e-5)
        rows.append(dict(split=subset, model="M1", method="logit", **baseline))
        for mode in MODES:
            names = names_for("base")[:-1] if mode == "no_history" else names_for(mode)
            part = params[(params.grid == .125) & (params["mode"] == mode)]
            v = part.set_index("parameter").loc[names, "estimate"].to_numpy()
            loss = m.calc(m.paths(v, mode), idx)
            if mode == "base":
                ref = loss
            delta = (loss - ref).sum(axis=1)
            losses.append(dict(split=subset, model=mode, action_nll=loss[:, 0].mean(),
                               winner_nll=loss[:, 1].mean(), joint_nll=loss.sum(axis=1).mean(),
                               diff_vs_base=delta.mean(), paired_se=delta.std(ddof=1)/np.sqrt(len(idx))))
            for method in ("prior", "posterior"):
                result = scores(f, *predictions(m, v, mode, method, f))
                if method == "posterior":
                    np.testing.assert_allclose(result["win_logloss"], loss[:, 1].mean(), atol=1e-8)
                    action = (result["a2_logloss"] + result["a3_logloss"]) * len(f)/len(idx)
                    np.testing.assert_allclose(action, loss[:, 0].mean(), atol=1e-8)
                rows.append(dict(split=subset, model=mode, method=method, **result))
    table = pd.DataFrame(rows)[["split", "model", "method", *COLUMNS]]
    table.to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(losses).to_csv(OUT / "likelihood.csv", index=False)
    print(table.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
