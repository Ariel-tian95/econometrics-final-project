"""Train E12 variants using only the shared 1,200 contests."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
sys.path.insert(0, str(HERE.parent / "src"))
from model import E12Model, fit, load_data
from estimate import training_start, names_for

MODES = ("base", "shared", "shift", "no_history")


class Experiment(E12Model):
    def _expand(self, v, mode):
        if mode == "no_history":
            if len(v) != 15:
                raise ValueError("Expected 15 free parameters")
            return np.r_[v, 0.]
        return super()._expand(v, mode)


def data():
    df, ids, counts, winners, sha = load_data(HERE.parents[1] / "田果.xlsx")
    order = df.contest_id.unique().copy()
    np.random.default_rng(2024).shuffle(order)
    split = pd.DataFrame(dict(contest_id=order,
                              split=np.repeat(["train", "val", "test"], [1200, 400, 400])))
    df["split"] = df.contest_id.map(split.set_index("contest_id").split)
    if df.split.value_counts()[["train", "val", "test"]].tolist() != [8442, 2716, 2759]:
        raise ValueError("Unexpected split")
    df["ci"] = pd.Index(ids).get_indexer(df.contest_id)
    return df, split, counts, winners, sha


def main():
    OUT.mkdir(exist_ok=True)
    df, split, counts, winners, sha = data()
    split.to_csv(OUT / "split.csv", index=False)
    print("data sha256", sha)
    tr = df.loc[df.split == "train", "ci"].unique()
    if len(tr) != 1200:
        raise ValueError("Bad training index")
    params, diagnostics = [], []
    for mode in MODES:
        if mode == "no_history":
            x, names = training_start("base")[:-1], names_for("base")[:-1]
        else:
            x, names = training_start(mode), names_for(mode)
        for grid in (0.25, 0.125):
            model = Experiment(grid, counts, winners)
            result = fit(model, mode, x, tr)
            x = result.x
            row = dict(mode=mode, grid=grid, k=len(x), nll=result.fun,
                       success=result.success, iterations=result.nit,
                       max_grad=np.abs(result.jac).max(), max_param=np.abs(x).max(),
                       message=result.message)
            print(row, flush=True)
            diagnostics.append(row)
            params.extend(dict(mode=mode, grid=grid, parameter=k, estimate=v)
                          for k, v in zip(names, x, strict=True))
            pd.DataFrame(params).to_csv(OUT / "parameters.csv", index=False)
            pd.DataFrame(diagnostics).to_csv(OUT / "fit.csv", index=False)


if __name__ == "__main__":
    main()
