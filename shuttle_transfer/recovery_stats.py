"""Recovery after label rotations, one definition for every agent.

Replaces the two definitions used so far (aggregate_drift.py: 95% of the
pre-rotation accuracy; analyze_drift.py: 90%) with a single one, applied to the
reproduction and extension drift runs alike.

Definition (stated in the paper):
  * pre-rotation accuracy  = mean reward over the PRE steps before the rotation
                             (default 100k)
  * recovered at step t    = first t >= rotation + WINDOW such that the mean reward
                             over the WINDOW steps ending at t (all after the
                             rotation) is >= THRESHOLD * pre-rotation accuracy
                             (default window 10k, threshold 0.95)
  * recovery time          = t - rotation
  * not recovered          = bar not reached before the next rotation or the end
                             of the run
  * also reported          = mean accuracy over the AFTER steps after each rotation
                             (default 100k)

Input: one .npy file of per-step rewards (0/1) per run, named <agent>_seed<k>.npy,
as written by run_experiments_drift.py. Several folders can be passed, so the
reproduction and extension runs are aggregated together.

Usage:
  python recovery_stats.py results/drift results/extension_drift \
      --out results/recovery --exclude random

  # report both thresholds side by side (e.g. for a footnote):
  python recovery_stats.py results/drift results/extension_drift --threshold 0.95 0.90
"""

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

FILE_RE = re.compile(r"^(?P<agent>.+)_seed(?P<seed>\d+)\.npy$")


def load_rewards(path):
    """Load a per-step reward array and check that it really is 0/1 rewards."""
    r = np.load(path, mmap_mode="r")
    r = np.asarray(r, dtype=np.float64).ravel()
    sample = r[: min(len(r), 200_000)]
    if not np.all((sample == 0) | (sample == 1)):
        sys.exit(
            f"{path}: values are not 0/1 rewards (first values: {sample[:5]}). "
            "This script expects per-step rewards. If the file holds cumulative "
            "regret, convert first with rewards = 0.93 - np.diff(regret, prepend=0)."
        )
    return r


def rotation_cases(rewards, every, pre, after, window, thresholds):
    """One dict per rotation in this run."""
    T = len(rewards)
    csum = np.concatenate(([0.0], np.cumsum(rewards)))  # csum[i] = sum(rewards[:i])
    cases = []
    rotations = list(range(every, T, every))
    for i, rot in enumerate(rotations):
        seg_end = rotations[i + 1] if i + 1 < len(rotations) else T
        pre_start = max(0, rot - pre)
        pre_acc = (csum[rot] - csum[pre_start]) / (rot - pre_start)
        after_end = min(rot + after, seg_end)
        after_acc = (csum[after_end] - csum[rot]) / (after_end - rot)

        # Trailing-window accuracy for every window that lies wholly after the rotation
        # and ends within the segment: window ending at t covers rewards[t-window:t].
        ends = np.arange(rot + window, seg_end + 1)
        if len(ends):
            win_acc = (csum[ends] - csum[ends - window]) / window
        else:
            win_acc = np.empty(0)

        case = {
            "rotation": i + 1,
            "step": rot,
            "pre_acc": pre_acc,
            "after_acc": after_acc,
        }
        for th in thresholds:
            hit = np.flatnonzero(win_acc >= th * pre_acc)
            case[f"recovery_{th:g}"] = int(ends[hit[0]] - rot) if len(hit) else None
        cases.append(case)
    return cases


def fmt_steps(x):
    return "–" if x is None or np.isnan(x) else f"{x / 1000:.0f}k"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", type=Path, help="folders with <agent>_seed<k>.npy reward files")
    ap.add_argument("--every", type=int, default=500_000, help="steps between rotations")
    ap.add_argument("--pre", type=int, default=100_000, help="steps before a rotation for the reference accuracy")
    ap.add_argument("--after", type=int, default=100_000, help="steps after a rotation for the post-rotation accuracy")
    ap.add_argument("--window", type=int, default=10_000, help="window for the recovery check")
    ap.add_argument("--threshold", type=float, nargs="+", default=[0.95],
                    help="fraction(s) of pre-rotation accuracy that counts as recovered")
    ap.add_argument("--seeds", type=int, nargs="*", default=list(range(10)), help="seeds to include")
    ap.add_argument("--exclude", nargs="*", default=["random"], help="agents to skip (case-insensitive)")
    ap.add_argument("--out", type=Path, default=Path("results/recovery"))
    args = ap.parse_args()

    exclude = {a.lower() for a in args.exclude}
    files = {}
    for d in args.dirs:
        if not d.is_dir():
            sys.exit(f"Not a folder: {d}")
        for p in sorted(d.glob("*.npy")):
            m = FILE_RE.match(p.name)
            if not m:
                continue
            agent, seed = m["agent"], int(m["seed"])
            if agent.lower() in exclude or seed not in args.seeds:
                continue
            key = (agent, seed)
            if key in files:
                print(f"note: {agent} seed {seed} found in both {files[key].parent} and {d}; using {d}")
            files[key] = p
    if not files:
        sys.exit("No <agent>_seed<k>.npy files found.")

    rows = []  # one per (agent, seed, rotation)
    for (agent, seed), path in sorted(files.items()):
        rewards = load_rewards(path)
        for c in rotation_cases(rewards, args.every, args.pre, args.after, args.window, args.threshold):
            rows.append({"agent": agent, "seed": seed, "file": str(path), **c})

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "recovery_cases.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Summary per agent, sorted by post-rotation accuracy.
    agents = sorted({r["agent"] for r in rows})
    summary = []
    for a in agents:
        rs = [r for r in rows if r["agent"] == a]
        s = {
            "agent": a,
            "seeds": len({r["seed"] for r in rs}),
            "cases": len(rs),
            "pre_acc": np.mean([r["pre_acc"] for r in rs]),
            "after_acc": np.mean([r["after_acc"] for r in rs]),
        }
        for th in args.threshold:
            times = [r[f"recovery_{th:g}"] for r in rs]
            ok = [t for t in times if t is not None]
            s[f"median_{th:g}"] = float(np.median(ok)) if ok else float("nan")
            s[f"notrec_{th:g}"] = sum(t is None for t in times)
        summary.append(s)
    summary.sort(key=lambda s: -s["after_acc"])

    th_desc = " / ".join(f"{th:.0%}" for th in args.threshold)
    lines = [
        f"Recovery after rotations (every {args.every // 1000}k steps). Recovered = accuracy over a "
        f"{args.window // 1000}k-step window, wholly after the rotation, reaches {th_desc} of the "
        f"accuracy in the {args.pre // 1000}k steps before it, before the next rotation or the end. "
        f"Median recovery is over recovered cases only.",
        "",
    ]
    header = ["Agent", "Seeds", f"Acc. {args.pre // 1000}k before", f"Acc. {args.after // 1000}k after"]
    for th in args.threshold:
        header += [f"Median recovery ({th:.0%})", f"Not recovered ({th:.0%})"]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))
    for s in summary:
        cells = [s["agent"], str(s["seeds"]), f"{s['pre_acc']:.1%}", f"{s['after_acc']:.1%}"]
        for th in args.threshold:
            cells += [fmt_steps(s[f"median_{th:g}"]), f"{s[f'notrec_{th:g}']}/{s['cases']}"]
        lines.append("| " + " | ".join(cells) + " |")

    # Warn where the reference accuracy had already collapsed: the bar is then met almost at once.
    low = {}
    for r in rows:
        if r["pre_acc"] < 0.2:
            low[r["agent"]] = low.get(r["agent"], 0) + 1
    if low:
        lines += ["", "Rotations whose pre-rotation accuracy was already below 20%, so the recovery "
                  "bar is trivially low (details in recovery_cases.csv):"]
        lines += [f"- {a}: {n} of {len([r for r in rows if r['agent'] == a])}" for a, n in sorted(low.items())]

    seeds_seen = {s["seeds"] for s in summary}
    if len(seeds_seen) > 1:
        lines += ["", "Warning: agents have different numbers of seeds: "
                  + ", ".join(f"{s['agent']} {s['seeds']}" for s in summary)]

    table = "\n".join(lines)
    (args.out / "recovery_table.md").write_text(table + "\n")
    print(table)
    print(f"\nWrote {args.out / 'recovery_table.md'} and {args.out / 'recovery_cases.csv'}")


if __name__ == "__main__":
    main()
