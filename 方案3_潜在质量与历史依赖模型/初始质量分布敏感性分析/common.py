from pathlib import Path
import os
import sys
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
OLD = ROOT.parent / "果果标准对比" / "results"
sys.path.insert(0, str(ROOT.parent / "src"))
from model import load_data, E12Model, fit, NAMES_SHARED
from estimate import training_start

def data():
    df, ids, counts, winners, sha = load_data(ROOT.parents[1] / "田果.xlsx")
    split = pd.read_csv(OLD / "split.csv")
    assert split.contest_id.is_unique and set(split.contest_id) == set(ids)
    labels = split.set_index("contest_id").split.reindex(ids).to_numpy()
    keep = np.isin(labels, ["train", "val"])
    # Preserve original first-appearance order for reproducing the optimizer.
    first = pd.Index(ids[keep]).get_indexer(df.contest_id.unique())
    idx = first[first >= 0]
    tr, va = [idx[labels[keep][idx] == s] for s in ("train", "val")]
    assert (len(tr), len(va)) == (1200, 400)
    return counts[keep], winners[keep], tr, va, ids[keep]

if __name__ == "__main__":
    c, w, tr, va, _ = data()
    x = training_start("shared")
    orig = pd.read_csv(OLD / "fit.csv")
    rows = []
    for h in (.25, .125):
        m = E12Model(h, c, w)
        r = fit(m, "shared", x, tr)
        x = r.x
        ref = orig[(orig["mode"] == "shared") & (orig.grid == h)].nll.item()
        rows.append(["train", h, ref, r.fun, r.fun-ref])
    ref = pd.read_csv(OLD / "likelihood.csv").query("split=='val' and model=='shared'").joint_nll.item()
    val = m.calc(m.paths(x, "shared"), va).sum(1).mean()
    rows.append(["val", h, ref, val, val-ref])
    print(rows, x, flush=True)
    assert max(abs(row[-1]) for row in rows) < 1e-7
    pd.DataFrame(rows, columns=["split","h","old","rerun","diff"]).to_csv(OUT/"baseline.csv", index=False)
    pd.DataFrame(dict(name=NAMES_SHARED, estimate=x)).to_csv(OUT/"baseline_x.csv", index=False)
