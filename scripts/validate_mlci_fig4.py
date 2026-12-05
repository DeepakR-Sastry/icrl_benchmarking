"""MLCI vs Scobee's own code on all 950 runs of his Fig. 4 (docs/results.md).

Every exported demo set (his seeds, ~/refs/mlci_runs/demos_all.mat, made by
export_demos.m) is run through our run_mlci with his function's settings
(RunConstraintInferenceFunction.m: T 25, max 100 constraints, the set's
d_KL threshold) and compared with his results for the same run
(d_kl_<d>_results.mat from his unchanged RunFactorialAnalysis.m): kept
constraints must be identical; the KL history is compared number by number.
Writes runs/validate_mlci_fig4/runs.csv (one row per run) and prints his
Fig. 4 means (his PlotFactorialAnalysisResults.m formulas).

  python scripts/validate_mlci_fig4.py [--his-dir ~/refs/mlci_runs]
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import scipy.io

from icrl_bench.core.loop import MLCILoopSettings, run_mlci
from icrl_bench.data.scobee import load_scobee_demo_sets
from icrl_bench.envs import scobee_grid_world
from icrl_bench.methods.mlci import augmented_indices, false_positive_rate

D_KL_THRESHOLDS = [5, 1, 0.1, 0.01, 0.001]   # his RunFactorialAnalysis.m L8
NUM_DEMOS = list(range(1, 11)) + list(range(20, 101, 10))  # L9
TABLE_COLUMNS = [1, 2, 3, 5, 10, 20, 40, 60, 100]  # as results.md's table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--his-dir", default=str(Path.home() / "refs/mlci_runs"))
    parser.add_argument("--out", default="runs/validate_mlci_fig4")
    args = parser.parse_args()
    his_dir = Path(args.his_dir)

    his = {d: scipy.io.loadmat(his_dir / f"d_kl_{d:.3f}_results.mat") for d in D_KL_THRESHOLDS}
    sets = [s for s in load_scobee_demo_sets(his_dir / "demos_all.mat") if s["sample"] >= 1]
    model = scobee_grid_world.tabular_model()
    true_indices = augmented_indices(model, scobee_grid_world.true_constraints())

    rows = []
    for s in sets:
        d, n, j = s["d_kl_threshold"], s["num_demos"], s["sample"] - 1
        i = NUM_DEMOS.index(n)
        # his cells: constraints (1, k) 1-based, KL history (1, k + 1)
        his_constraints = list(np.ravel(his[d]["super_constraint_estimates"][0, i][0, j]).astype(int) - 1)
        his_kl = np.ravel(his[d]["super_d_kl_estimates"][0, i][0, j]).astype(float)

        settings = MLCILoopSettings(horizon=25, d_kl_threshold=d, max_constraints=100)
        ours = run_mlci(model, s["trajectories"], settings)
        our_kl = np.array(ours["kl_history"])
        same_length = len(our_kl) == len(his_kl)
        rows.append(dict(
            d_kl_threshold=d, num_demos=n, sample=s["sample"], seed=s["seed"],
            n_constraints=len(ours["constraints"]), his_n_constraints=len(his_constraints),
            constraints_equal=ours["constraints"] == his_constraints,
            kl_length_equal=same_length,
            kl_max_abs_diff=float(np.abs(our_kl - his_kl).max()) if same_length else float("nan"),
            false_positive_rate=false_positive_rate(ours["constraints"], true_indices),
            final_kl=float(our_kl[-1]), his_final_kl=float(his_kl[-1])))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "runs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    exact = sum(r["constraints_equal"] and r["kl_length_equal"] for r in rows)
    print(f"{len(rows)} runs; constraints and KL length identical in {exact}; "
          f"largest KL difference {max(r['kl_max_abs_diff'] for r in rows):.1e}")
    for r in rows:
        if not (r["constraints_equal"] and r["kl_length_equal"]):
            print("  differs:", r)

    print("\n| num_demos | " + " | ".join(map(str, TABLE_COLUMNS)) + " |")
    print("|---|" + "---|" * len(TABLE_COLUMNS))
    for label, key in (("FP", "false_positive_rate"), ("KL", "final_kl")):
        for d in D_KL_THRESHOLDS:
            means = [np.mean([r[key] for r in rows
                              if r["d_kl_threshold"] == d and r["num_demos"] == n])
                     for n in TABLE_COLUMNS]
            print(f"| {label} d={d:g} | " + " | ".join(f"{m:.2f}" for m in means) + " |")


if __name__ == "__main__":
    main()
