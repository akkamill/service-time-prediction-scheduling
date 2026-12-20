"""Follow-up to the equal-booked-time experiment: how cost depends on the total booked time, and an exact 2 x 2 split
of the tuned-profile gain into 'profile' and 'scale' (comments C200, C222, C225).

Sweep: every session books k x 11.78 min x n (k = 0.85 ... 1.20), for Model A, Model C (squared-error), both with
plain slots and with their tuned profiles, and perfect information. 2019, four scenarios, 40 runs, common random numbers.
2 x 2: Model A and Model C with profile on/off, each at the plain scale and at the shaped scale chosen on 2018.
"""
from joblib import Parallel, delayed

from rev_common import *  # noqa: F403

NAMES = ["Model A", "Model C (squared-error)", "Model A, tuned shape", "Model C, tuned shape", "Perfect information"]
KS = [0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20]

if __name__ == "__main__":
    sweep = pd.concat(Parallel(n_jobs=JOBS)(delayed(sweep_job)(n, k, sc) for n in NAMES for k in KS for sc in SCEN_ORDER), ignore_index=True)
    sweep.round(4).to_csv(OUT / "sweep_per_session.csv.gz", index=False, lineterminator="\n")
    curve = sweep.groupby(["scenario", "policy", "k"], sort=False)[["booked_min", "mean_wait", "idle_min", "overtime_min", "cost_Balanced"]].mean().reset_index()
    curve.round(3).to_csv(OUT / "sweep_curves.csv", index=False, lineterminator="\n")
    best = curve.loc[curve.groupby(["scenario", "policy"], sort=False).cost_Balanced.idxmin()]
    best.round(2).to_csv(OUT / "sweep_best_k.csv", index=False, lineterminator="\n")

    # exact 2 x 2 on the paper's design
    cells = {("Model A", "plain scale"): ("Model A", 1.05), ("Model A", "shaped scale"): ("Model A", 1.00),
             ("Model A, tuned shape", "plain scale"): ("Model A, tuned shape", 1.05), ("Model A, tuned shape", "shaped scale"): ("Model A, tuned shape", 1.00),
             ("Model C (squared-error)", "plain scale"): ("Model C (squared-error)", 1.05), ("Model C (squared-error)", "shaped scale"): ("Model C (squared-error)", 0.95),
             ("Model C, tuned shape", "plain scale"): ("Model C, tuned shape", 1.05), ("Model C, tuned shape", "shaped scale"): ("Model C, tuned shape", 0.95)}
    jobs = [(key, sc) for key in cells for sc in SCEN_ORDER]
    blocks = Parallel(n_jobs=JOBS)(delayed(run_block)("paper", cells[key][0], sc, *SCENARIOS[sc], 40, {cells[key][0]: cells[key][1]}) for key, sc in jobs)
    rows = []
    for (key, sc), f in zip(jobs, blocks):
        rows.append(f.groupby("session")[["booked_min", "mean_wait", "idle_min", "overtime_min", "cost_Balanced"]].mean().reset_index().assign(cell=f"{key[0]} | {key[1]}", scenario=sc))
    two = pd.concat(rows, ignore_index=True)
    two_sum = two.groupby(["scenario", "cell"], sort=False)[["booked_min", "mean_wait", "idle_min", "overtime_min", "cost_Balanced"]].mean()
    two_sum.round(3).to_csv(OUT / "two_by_two_summary.csv", lineterminator="\n")
    # contrasts against plain Model A at its plain scale, with session bootstrap
    out = []
    for sc, part in two.groupby("scenario", sort=False):
        wide = part.pivot(index="session", columns="cell", values="cost_Balanced")
        ref = "Model A | plain scale"
        for cell in wide.columns:
            if cell == ref:
                continue
            d, lo, hi = session_boot(wide[ref], wide[cell])
            out.append({"scenario": sc, "cell": cell, "against": ref, "difference": d, "ci_low": lo, "ci_high": hi})
        for a, b in [("Model A | plain scale", "Model A, tuned shape | plain scale"), ("Model A | shaped scale", "Model A, tuned shape | shaped scale"),
                     ("Model C (squared-error) | plain scale", "Model C, tuned shape | plain scale"), ("Model C (squared-error) | shaped scale", "Model C, tuned shape | shaped scale"),
                     ("Model A | shaped scale", "Model C (squared-error) | shaped scale"), ("Model A, tuned shape | shaped scale", "Model C, tuned shape | shaped scale")]:
            d, lo, hi = session_boot(wide[a], wide[b])
            out.append({"scenario": sc, "cell": b, "against": a, "difference": d, "ci_low": lo, "ci_high": hi})
    contrasts = pd.DataFrame(out)
    contrasts.round(3).to_csv(OUT / "two_by_two_contrasts.csv", index=False, lineterminator="\n")

    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 500, "display.max_colwidth", 60)
    curve["sc"] = curve.scenario.map(SHORT)
    print(curve.pivot_table(index=["policy", "k"], columns="sc", values="cost_Balanced", sort=False).round(1).to_string())
    print(best.round(1).to_string(index=False))
    print(two_sum.round(1).to_string())
    contrasts["t"] = contrasts.apply(lambda r: f"{r.difference:+.1f} ({r.ci_low:+.1f} to {r.ci_high:+.1f})", axis=1)
    print(contrasts.pivot_table(index=["against", "cell"], columns="scenario", values="t", aggfunc="first", sort=False).to_string())
