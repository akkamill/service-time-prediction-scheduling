"""Verification and sensitivity checks reported in the paper.

C200  Does the slot profile keep the total booked time? (per session, shaped against plain at the same scale)
C155  M/M/1 verification through the project's queue engine, with the formulas used.
C55   Sensitivity: simulate only the 6,637 visits of the released file (drop the 216 removed visits).
C226  One sensitivity table: each assumption, the main comparisons against Model A, four scenarios, with 95% intervals.
Needs results/main_per_session.csv.gz from 02_equal_booked_time.py.
"""
from joblib import Parallel, delayed

from rev_common import *  # noqa: F403

REPS = 40
scales = {k: v for k, v in json.loads((OUT / "scales_used.json").read_text(encoding="utf-8")).items()}
MAIN = ["Model A", "Model C (squared-error)", "Model A, tuned shape", "Model C, tuned shape"]

if __name__ == "__main__":
    # ------------------------------------------------------------ C200: profile normalisation
    rows = []
    for name in ["Model A, tuned shape", "First visit × cancer, tuned shape", "Model C, tuned shape"]:
        column, scale, shape = STRATEGIES[name]
        for s in IDS:
            p = PRED[s]
            plain = p[column].to_numpy(float)
            shaped = relative_slots(p, column, shape)
            n = len(plain)
            rows.append({"policy": name, "session": s, "n": n, "ratio_shaped_to_plain_same_scale": shaped.sum() / plain.sum(),
                         "discrete_profile_mean": dome_profile((np.arange(n) + 0.5) / n, *shape).mean()})
    norm = pd.DataFrame(rows)
    norm_summary = norm.groupby("policy").agg(sessions=("session", "size"), ratio_mean=("ratio_shaped_to_plain_same_scale", "mean"),
                                              ratio_min=("ratio_shaped_to_plain_same_scale", "min"), ratio_max=("ratio_shaped_to_plain_same_scale", "max"),
                                              profile_mean_min=("discrete_profile_mean", "min"), profile_mean_max=("discrete_profile_mean", "max"))
    norm_summary.round(4).to_csv(OUT / "profile_normalisation_check.csv", lineterminator="\n")
    print(norm_summary.round(4).to_string(), flush=True)

    # ------------------------------------------------------------ C155: M/M/1
    lam, mu = 1 / 15, 1 / 10
    rho = lam / mu
    mm1 = pd.DataFrame(Parallel(n_jobs=JOBS)(delayed(mm1_rep)(r) for r in range(100)))
    theory = {"Wq": rho / (mu - lam), "W": 1 / (mu - lam), "Lq": rho ** 2 / (1 - rho), "utilisation": rho}
    ver = pd.DataFrame([{"measure": k, "theory": v, "simulated_mean": mm1[k].mean(),
                         "ci_low": mm1[k].mean() - 1.96 * mm1[k].std(ddof=1) / 10, "ci_high": mm1[k].mean() + 1.96 * mm1[k].std(ddof=1) / 10} for k, v in theory.items()])
    ver.round(4).to_csv(OUT / "mm1_verification.csv", index=False, lineterminator="\n")
    print(ver.round(3).to_string(index=False), flush=True)

    # ------------------------------------------------------------ C55 and C226: changed assumptions
    variants = ["no early start", "recorded durations", "released file only"]
    jobs = [(v, d, n, sc) for v in variants for d in ["paper", "equal240"] for n in MAIN for sc in SCEN_ORDER]
    frames = pd.concat(Parallel(n_jobs=JOBS)(delayed(variant_job)(v, d, n, sc, REPS, scales) for v, d, n, sc in jobs), ignore_index=True)
    vsum = frames.groupby(["variant", "design", "scenario", "policy"], sort=False)[["booked_min", "mean_wait", "idle_min", "overtime_min", "cost_Balanced", "started_early_pct"]].mean()
    vsum.round(3).to_csv(OUT / "sensitivity_variant_summary.csv", lineterminator="\n")

    def diffs_from(frame, metric):
        out = []
        for (d, sc), part in frame.groupby(["design", "scenario"], sort=False):
            x = paired_interval(part, REFERENCE, metric)
            out.append(x[x.policy != REFERENCE].assign(design=d, scenario=sc))
        return pd.concat(out)

    rows = []
    for v, part in frames.groupby("variant", sort=False):
        rows.append(diffs_from(part, "cost_Balanced").assign(assumption=v))
    # assumptions that only change how the main runs are scored
    main = pd.read_csv(OUT / "main_per_session.csv.gz")
    main = main[main.design.isin(["paper", "equal240"]) & main.policy.isin(MAIN)].copy()
    main["cost_patient_first"] = main.mean_wait * main.n + 0 * main.idle_min + 5 * main.overtime_min
    main["cost_physician_first"] = main.mean_wait * main.n + 10 * main.idle_min + 10 * main.overtime_min
    for metric, label in [("cost_Balanced", "main assumptions"), ("cost_from_arrival", "waiting counted from arrival"),
                          ("cost_patient_first", "weights 1 : 0 : 5 (patient-first)"), ("cost_physician_first", "weights 1 : 10 : 10 (physician-first)")]:
        x = diffs_from(main, metric)
        x["metric"] = metric
        rows.append(x.assign(assumption=label))
    sens = pd.concat(rows, ignore_index=True)
    sens.round(3).to_csv(OUT / "sensitivity_differences.csv", index=False, lineterminator="\n")

    sens["txt"] = sens.apply(lambda r: f"{r.difference:+.1f} ({r.ci_low:+.1f} to {r.ci_high:+.1f})" + ("" if r.ci_low <= 0 <= r.ci_high else " *"), axis=1)
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 500, "display.max_colwidth", 40)
    print(sens.pivot_table(index=["design", "assumption", "policy"], columns="scenario", values="txt", aggfunc="first", sort=False).to_string())
    print(vsum.round(1).to_string())
