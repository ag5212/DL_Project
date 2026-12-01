"""Run the Cover Type agents, unchanged, on Statlog (Shuttle).

Transfer test: every agent keeps the hyperparameters chosen on Cover Type
(nothing is retuned). Same protocol as Cover Type: rows shuffled once with
seed 42 and replayed in a loop, each seed starts at its own random row, reward 1
when the chosen class is correct. Drift = labels rotate circularly every
DRIFT_EVERY steps: after d rotations the rewarded action is (y + d) mod 7.

Output: one .npy file of per-step rewards (uint8) per run, named
results/shuttle/<setting>/<agent>_seed<k>.npy, the same layout as results/drift,
so recovery_stats.py and summarize_shuttle.py read it directly.

Usage:
  python run_shuttle.py                         # all agents, seeds 0-9, both settings
  python run_shuttle.py --agents nb2 ensce_g0.005_lr1 --seeds 0 1 --horizon 20000   # quick check
  python run_shuttle.py --workers 4
"""
import sys
import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neuralbandit.agents import make_agent as make_repo_agent
from neuralbandit.bandit import run

HORIZON = 500_000        # ~9 passes over 58,000 rows
DRIFT_EVERY = 100_000    # 4 rotations in 500k steps
N_ACTIONS = 7
SHUFFLE_SEED = 42        # same single shuffle as Cover Type

# The agents in results/drift, under the names your code already uses.
AGENTS = [
    "nb2", "nb3",
    "ensce_g0.005_lr1",      # Ens-CE (main)
    "boot_avg_p1",           # Ens-SE
    "nb1g0_h100_lr1",        # Single NB1
    "nb1ce_g0_lr0.1",        # Single NB1, cross-entropy
    "nucb_nu0.01_lam1.0",    # Neural UCB
    "linucb", "cts", "banditron", "random",
]

SHUFFLE_HERE = True


def make_agent(name, n_inputs, n_actions, seed):
    if n_actions != 7:
        raise SystemExit("make_agent builds 7-action agents; Shuttle has 7 classes.")
    return make_repo_agent(name, seed, n_actions=n_actions, n_features=n_inputs)


def simulate(agent, X, y, horizon, seed, drift_every):
    """Run the repository implementation with the same start row and drift protocol."""
    out = run(agent, X, y, horizon, seed, drift_every=drift_every or None, n_actions=7)
    rewards = np.asarray(out[0] if isinstance(out, tuple) else out).ravel()
    if len(rewards) != horizon or not np.all((rewards == 0) | (rewards == 1)):
        raise SystemExit(f"bandit.run returned {type(out).__name__} of length {len(rewards)}; expected "
                         f"{horizon} per-step 0/1 rewards. Adjust simulate() to pull the rewards out.")
    return rewards.astype(np.uint8)
# =============================================================================


def load_data(data_dir):
    X = np.load(Path(data_dir) / "shuttle_X.npy")
    y = np.load(Path(data_dir) / "shuttle_y.npy")
    if not SHUFFLE_HERE:
        return X, y
    order = np.random.default_rng(SHUFFLE_SEED).permutation(len(y))
    return X[order], y[order]


def run_one(name, seed, X, y, horizon, drift_every):
    """Build the agent and play `horizon` steps with your run(); return per-step rewards (uint8)."""
    agent = make_agent(name, X.shape[1], N_ACTIONS, seed)
    return simulate(agent, X, y, horizon, seed, drift_every)


def job(args):
    name, seed, setting, data_dir, out_dir, horizon, drift_every = args
    path = Path(out_dir) / setting / f"{name}_seed{seed}.npy"
    if path.exists():
        return f"skip  {setting:10s} {name} seed {seed}"
    X, y = load_data(data_dir)
    t0 = time.time()
    rewards = run_one(name, seed, X, y, horizon, drift_every if setting == "drift" else 0)
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, rewards)
    os.replace(tmp, path)                        # atomic: no half-written results
    return f"done  {setting:10s} {name} seed {seed}: acc {rewards.mean():.4f}, {time.time() - t0:.0f} s"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agents", nargs="+", default=AGENTS)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    ap.add_argument("--settings", nargs="+", default=["stationary", "drift"], choices=["stationary", "drift"])
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--drift-every", type=int, default=DRIFT_EVERY)
    script_dir = Path(__file__).resolve().parent
    ap.add_argument("--data", default=str(script_dir / "data"))
    ap.add_argument("--out", default=str(script_dir / "results" / "shuttle"))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    for s in args.settings:
        (Path(args.out) / s).mkdir(parents=True, exist_ok=True)
    jobs = [(a, k, s, args.data, args.out, args.horizon, args.drift_every)
            for s in args.settings for a in args.agents for k in args.seeds]
    print(f"{len(jobs)} runs, {args.workers} workers, horizon {args.horizon:,}")
    if args.workers == 1:
        for j in jobs:
            print(job(j), flush=True)
    else:
        with Pool(args.workers) as pool:
            for msg in pool.imap_unordered(job, jobs):
                print(msg, flush=True)


if __name__ == "__main__":
    main()