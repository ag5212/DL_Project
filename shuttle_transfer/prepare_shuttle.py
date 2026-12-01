"""Encode Statlog (Shuttle) exactly as Forest Cover Type was encoded.

Cover Type pipeline (decision 7 in the paper): every continuous variable is cut
into 5 equal-frequency bins (quintile edges computed on the full dataset with
pandas qcut) and one-hot encoded; the result is a uint8 matrix of binary inputs.
Shuttle has 9 numeric attributes and no binary columns, so the same procedure
gives up to 45 binary inputs with exactly 9 ones per row. Where a variable has
too few distinct values for 5 distinct quintile edges, duplicate edges are
dropped (qcut duplicates="drop") and that variable gets fewer bins; the script
reports how many.

Labels: classes 1-7 become 0-6, so the 7 actions line up with Cover Type's 7.

Source: UCI Statlog (Shuttle), via OpenML dataset 40685 (https://www.openml.org/d/40685):
58,000 rows, 9 numeric attributes, about 80% class 1. UCI's own CSV export of this
dataset is missing two attributes, which is why the script stops on it.

Usage:
  python prepare_shuttle.py                      # downloads shuttle.arff from OpenML
  python prepare_shuttle.py --csv path/to/shuttle.arff   (or a .csv with 9 features + class)
Writes data/shuttle_X.npy (uint8), data/shuttle_y.npy (int64) and
data/shuttle_bin_edges.json. Rows are saved in the original order; shuffle them
the same way as Cover Type (once, seed 42) when you load them.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# UCI's CSV export (static/public/148/data.csv) has only 7 of the 9 attributes, so use
# OpenML's complete copy of the same UCI data (dataset 40685: 58,000 rows, A1-A9 + class).
OPENML_ARFF = "https://www.openml.org/data/download/4965262/shuttle.arff"
N_BINS = 5


def read_arff(src):
    """Minimal ARFF reader (numeric attributes + nominal class), from a URL or a path."""
    if str(src).startswith("http"):
        from urllib.request import urlopen
        text = urlopen(src).read().decode("utf-8", errors="replace")
    else:
        text = Path(src).read_text(errors="replace")
    names, rows, in_data = [], [], False
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("%"):
            continue
        if in_data:
            rows.append([v.strip().strip("'\"") for v in s.split(",")])
        elif s.lower().startswith("@attribute"):
            names.append(s.split()[1].strip("'\""))
        elif s.lower().startswith("@data"):
            in_data = True
    return pd.DataFrame(rows, columns=names).apply(pd.to_numeric)


def load_raw(src):
    src = src or OPENML_ARFF
    df = read_arff(src) if str(src).lower().endswith(".arff") else pd.read_csv(src)
    df.columns = [str(c).strip() for c in df.columns]
    target = next((c for c in df.columns if c.lower() == "class"), df.columns[-1])
    feats = [c for c in df.columns if c != target]
    if len(df) != 58_000 or len(feats) != 9:
        raise SystemExit(
            f"Expected 58,000 rows and 9 features, got {len(df):,} rows and {len(feats)} features "
            f"({feats}). Check the file: Shuttle has 9 numeric attributes plus the class."
        )
    return df[feats].astype(float), df[target].astype(int), feats


def encode(features):
    blocks, edges, bins_per_feature = [], {}, {}
    for col in features.columns:
        binned, e = pd.qcut(features[col], q=N_BINS, labels=False, retbins=True, duplicates="drop")
        n = int(binned.max()) + 1
        onehot = np.zeros((len(features), n), dtype=np.uint8)
        onehot[np.arange(len(features)), binned.to_numpy().astype(int)] = 1
        blocks.append(onehot)
        edges[col] = [float(v) for v in e]
        bins_per_feature[col] = n
    return np.hstack(blocks), edges, bins_per_feature


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", help="local .arff or .csv copy (default: download from OpenML)")
    ap.add_argument("--out", type=Path, default=Path("data"))
    args = ap.parse_args()

    features, labels, names = load_raw(args.csv)
    X, edges, bins = encode(features)

    classes = sorted(labels.unique())
    if classes != list(range(1, 8)):
        raise SystemExit(f"Expected classes 1-7, found {classes}")
    y = (labels.to_numpy() - 1).astype(np.int64)

    # Same checks as for Cover Type: binary, a fixed number of ones per row.
    assert X.dtype == np.uint8 and set(np.unique(X)) <= {0, 1}
    ones = X.sum(axis=1)
    assert np.all(ones == len(names)), "every row should have exactly one bin set per feature"

    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "shuttle_X.npy", X)
    np.save(args.out / "shuttle_y.npy", y)
    (args.out / "shuttle_bin_edges.json").write_text(json.dumps(edges, indent=2))

    counts = np.bincount(y, minlength=7)
    print(f"X: {X.shape[0]:,} x {X.shape[1]} uint8, {ones[0]} ones per row")
    print("Bins per feature:", ", ".join(f"{k} {v}" for k, v in bins.items()))
    short = [k for k, v in bins.items() if v < N_BINS]
    if short:
        print(f"  {len(short)} feature(s) got fewer than {N_BINS} bins (too few distinct values): {short}")
    print("Class counts (0-6):", counts.tolist())
    print("Class shares:", ", ".join(f"{c / len(y):.2%}" for c in counts))
    print(f"Majority-class accuracy: {counts.max() / len(y):.2%}")
    print(f"Wrote {args.out / 'shuttle_X.npy'}, shuttle_y.npy, shuttle_bin_edges.json")


if __name__ == "__main__":
    main()