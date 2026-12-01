"""Summarize the Shuttle runs: one table per setting, paired against NB2.

The 0.93 regret reference was Cover Type's offline classifier, so it does not
apply here. We report mistakes (sum of 1 - reward, the 0/1 regret used in the
Neural UCB / Neural TS classification experiments) and accuracy over the last
WINDOW steps. A majority-class reference (always play class 1, ~80% of rows) is
added to the stationary table.

Usage:
  python summarize_shuttle.py                 # reads results/shuttle/{stationary,drift}
  python summarize_shuttle.py --window 50000 --reference nb2
Writes results/shuttle/summary_<setting>.md.
"""

import argparse
import re
from pathlib import Path

import numpy as np

FILE_RE = re.compile(r"^(?P<agent>.+)_seed(?P<seed>\d+)\.npy$")
SHUFFLE_SEED = 42


def load_runs(folder):
    runs = {}
    for p in sorted(Path(folder).glob("*.npy")):
        m = FILE_RE.match(p.name)
        if m:
            runs.setdefault(m["agent"], {})[int(m["seed"])] = np.load(p).astype(np.float64)
    return runs


def majority_runs(data_dir, seeds, horizon):
    """Rewards of always playing the majority class, with each seed's own start row."""
    y = np.load(Path(data_dir) / "shuttle_y.npy")
    y = y[np.random.default_rng(SHUFFLE_SEED).permutation(len(y))]
    majority = np.bincount(y).argmax()
    out = {}
    for s in seeds:
        start = int(np.random.default_rng(s).integers(len(y)))
        idx = (start + np.arange(horizon)) % len(y)
        out[s] = (y[idx] == majority).astype(np.float64)
    return out


def summarize(runs, reference, window, checkpoints):
    rows = []
    ref = runs.get(reference)
    for agent, seeds in runs.items():
        ks = sorted(seeds)
        mistakes = np.array([(1 - seeds[k]).sum() for k in ks])
        row = {
            "agent": agent,
            "seeds": len(ks),
            "mistakes": mistakes.mean(),
            "mistakes_sd": mistakes.std(),
            "last": np.mean([seeds[k][-window:].mean() for k in ks]),
            "last_sd": np.std([seeds[k][-window:].mean() for k in ks]),
            "checkpoints": [np.mean([(1 - seeds[k][:c]).sum() for k in ks]) for c in checkpoints],
        }
        if ref is not None and agent != reference:
            common = [k for k in ks if k in ref]
            diff = np.array([(1 - seeds[k]).sum() - (1 - ref[k]).sum() for k in common])
            row["paired"] = (diff.mean(), int((diff < 0).sum()), len(common))
        rows.append(row)
    rows.sort(key=lambda r: r["mistakes"])
    return rows


def table(rows, reference, window, checkpoints):
    cps = [f"{c // 1000}k" for c in checkpoints]
    head = ["Agent", "Seeds", "Mistakes (total)", *[f"Mistakes at {c}" for c in cps],
            f"Acc. last {window // 1000}k", f"vs {reference} (mean diff, wins)"]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        paired = "-"
        if "paired" in r:
            d, w, n = r["paired"]
            paired = f"{d:+,.0f} ({w}/{n})"
        out.append("| " + " | ".join([
            r["agent"], str(r["seeds"]), f"{r['mistakes']:,.0f} +/- {r['mistakes_sd']:,.0f}",
            *[f"{v:,.0f}" for v in r["checkpoints"]],
            f"{r['last']:.2%} +/- {r['last_sd'] * 100:.2f}", paired]) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    script_dir = Path(__file__).resolve().parent
    ap.add_argument("--results", default=str(script_dir / "results" / "shuttle"))
    ap.add_argument("--data", default=str(script_dir / "data"))
    ap.add_argument("--reference", default="nb2")
    ap.add_argument("--window", type=int, default=50_000)
    ap.add_argument("--checkpoints", type=int, nargs="+", default=[10_000, 50_000, 100_000])
    args = ap.parse_args()

    for setting in ["stationary", "drift"]:
        folder = Path(args.results) / setting
        runs = load_runs(folder)
        if not runs:
            print(f"(no runs in {folder})")
            continue
        horizons = {len(r) for seeds in runs.values() for r in seeds.values()}
        if len(horizons) > 1:
            raise SystemExit(f"{folder}: runs have different lengths {sorted(horizons)}")
        horizon = horizons.pop()
        if setting == "stationary" and (Path(args.data) / "shuttle_y.npy").exists():
            seeds = sorted({k for s in runs.values() for k in s})
            runs["majority class (reference)"] = majority_runs(args.data, seeds, horizon)
        rows = summarize(runs, args.reference, args.window, args.checkpoints)
        text = (f"Shuttle, {setting}, {horizon:,} steps. Mistakes = sum of (1 - reward). "
                f"Paired column: mean difference in total mistakes against {args.reference} "
                f"(negative = fewer) and seeds where the agent made fewer.\n\n"
                + table(rows, args.reference, args.window, args.checkpoints))
        (Path(args.results) / f"summary_{setting}.md").write_text(text + "\n", encoding="utf-8")
        print(text, "\n")


if __name__ == "__main__":
    main()
