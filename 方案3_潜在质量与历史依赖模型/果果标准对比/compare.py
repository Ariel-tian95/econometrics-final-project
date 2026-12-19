"""Join new test scores with published numbers frozen at main 80bce72."""
import pandas as pd
from score import COLUMNS, OUT


def main():
    # References and stage numbering are documented in README.md.
    reference = pd.DataFrame([
        ["S1-B", 1.2535, .4911, 1.3621, .3182, 1.7407, .8006, .2600],
        ["S2", 1.2537, .4911, 1.3741, .3128, 1.7511, .8057, .2675],
        ["S4.1-R3", 1.2690, .4911, 1.3866, .3128, 1.8677, .8383, .1475],
    ], columns=["model", *COLUMNS])
    reference["source"] = "main@80bce72"
    scores = pd.read_csv(OUT / "metrics.csv")
    own = scores[(scores.split == "test") & (scores.method != "posterior")].copy()
    own["source"] = "rerun-" + own.method
    table = pd.concat([own, reference], ignore_index=True)[["model", "source", *COLUMNS]]
    table.to_csv(OUT / "comparison.csv", float_format="%.4f", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
