"""The controlled experiment with the same total booked time, and the individual measures.

Three designs, all on the same 194 sessions of 2019, the same four arrival scenarios, the same service times and the
same random numbers (common random numbers: replication r of session s uses the same draws in every strategy):
  paper     each strategy books prediction x profile x its own scale tuned on 2018 (the manuscript's design);
  equal240  each strategy's slots are rescaled so every session books exactly 240 minutes;
  equalA    each strategy's slots are rescaled so every session books what Model A books in the paper design
            (1.05 x 11.78 min x n), a second fixed total, to check that the conclusion does not depend on the value 240.
Rescaling multiplies all slots of a session by one factor, so each strategy keeps its relative slot allocation.

Part 0 chooses the scale of Model C (absolute-error) on 2018 Q4 the same way as the other plain strategies, and checks
what the scale search would choose if all four scenarios were averaged instead of the late and early ones (comment C198).
Part 3 repeats the designs in the 103 calibration settings that fit 2018 almost equally well (10 runs each).
All 2019 results are exploratory (the planned 2019 run was made on 2 November 2026).
"""
from joblib import Parallel, delayed

from rev_common import *  # noqa: F403

REPS, REPS_SET = 40, 10
PLAIN = ["Model A", "First visit", "First visit × cancer", "Model B (K=3)", "Model B (K=4)", "Model C (absolute-error)", "Model C (squared-error)"]
DESIGNS = ["paper", "equal240", "equalA"]

if __name__ == "__main__":
    # ------------------------------------------------------------ part 0: scales on 2018 Q4
    grid = pd.DataFrame(Parallel(n_jobs=JOBS)(delayed(q4_job)(n, float(k), sc) for n in PLAIN for k in SCALES for sc in SCEN_ORDER))
    grid.round(3).to_csv(OUT / "q4_2018_scale_grid_all_scenarios.csv", index=False, lineterminator="\n")
    pick = lambda frame: frame.groupby(["policy", "scale"], sort=False).cost.mean().reset_index().pipe(lambda a: a.loc[a.groupby("policy", sort=False).cost.idxmin()]).set_index("policy").scale
    two = pick(grid[grid.scenario.isin(BASELINES)])
    four = pick(grid)
    scale_check = pd.DataFrame({"paper_scale": {n: STRATEGIES[n][1] for n in PLAIN}, "chosen_late_and_early": two, "chosen_all_four": four})
    scale_check.to_csv(OUT / "q4_2018_scale_choice.csv", lineterminator="\n")
    print(scale_check, flush=True)
    for n in PLAIN:
        if STRATEGIES[n][1] is not None:
            assert abs(two[n] - STRATEGIES[n][1]) < 1e-9, ("reproduction check failed", n, two[n], STRATEGIES[n][1])
    scales = {"Model C (absolute-error)": float(two["Model C (absolute-error)"]), "Perfect information": 1.0}
    (OUT / "scales_used.json").write_text(json.dumps({n: (scales.get(n) or STRATEGIES[n][1]) for n in STRATEGIES}, indent=2, ensure_ascii=False), encoding="utf-8")

    # ------------------------------------------------------------ part 1: 2019, three designs, four scenarios
    blocks = Parallel(n_jobs=JOBS)(delayed(run_block)(d, n, sc, *SCENARIOS[sc], REPS, scales) for d in DESIGNS for n in STRATEGIES for sc in SCEN_ORDER)
    frames = pd.concat(blocks, ignore_index=True)
    keep = ["design", "scenario", "policy", "session", "rep", "n", "booked_min", "mean_wait", "mean_wait_from_arrival", "p90_wait", "over_30_pct",
            "idle_min", "overtime_min", "end_min", "utilisation_pct", "cost_Balanced", "cost_from_arrival", "started_early_pct"]
    per_session = frames[keep].groupby(["design", "scenario", "policy", "session"], sort=False).mean(numeric_only=True).drop(columns="rep").reset_index()
    per_session.round(4).to_csv(OUT / "main_per_session.csv.gz", index=False, lineterminator="\n")

    cols = ["booked_min", "mean_wait", "idle_min", "overtime_min", "cost_Balanced", "mean_wait_from_arrival", "cost_from_arrival", "p90_wait", "over_30_pct", "end_min", "utilisation_pct"]
    summary = frames.groupby(["design", "scenario", "policy"], sort=False)[cols].mean().reset_index()
    summary.round(3).to_csv(OUT / "main_summary.csv", index=False, lineterminator="\n")

    # reproduction check: the paper design must give the manuscript's Table 8
    t8 = summary[(summary.design == "paper")].set_index(["scenario", "policy"]).cost_Balanced
    for (sc, n), v in {("Calibrated: leaning late", "Model A"): 633.03, ("Staff-informed: early", "Model C (squared-error)"): 242.57,
                       ("Calibrated: leaning late", "Model C, tuned shape"): 590.06, ("On time but very variable", "Model A, tuned shape"): 470.97}.items():
        assert abs(t8[(sc, n)] - v) < 0.05, ("Table 8 not reproduced", sc, n, t8[(sc, n)], v)

    # Monte Carlo error of each mean (comment C214): SD of the 40 replication means / sqrt(40)
    rep_means = frames.groupby(["design", "scenario", "policy", "rep"], sort=False).cost_Balanced.mean()
    mc = rep_means.groupby(["design", "scenario", "policy"], sort=False).agg(lambda v: v.std(ddof=1) / np.sqrt(len(v))).rename("mc_se_cost").reset_index()
    mc.round(3).to_csv(OUT / "monte_carlo_error.csv", index=False, lineterminator="\n")

    # paired differences against Model A in the same design, 4 measures, session bootstrap
    rows = []
    for (d, sc), part in frames.groupby(["design", "scenario"], sort=False):
        for metric in METRICS:
            x = paired_interval(part, REFERENCE, metric)
            rows.append(x[x.policy != REFERENCE].assign(design=d, scenario=sc, against=REFERENCE))
    # and the same strategy across designs (what changing only the total booked time does)
    for (sc, n), part in frames.groupby(["scenario", "policy"], sort=False):
        part = part.assign(policy=part.design)
        for metric in METRICS:
            x = paired_interval(part, "paper", metric)
            rows.append(x[x.policy != "paper"].rename(columns={"policy": "design"}).assign(policy=n, scenario=sc, against="same strategy, paper design"))
    # reproducing replication-count sensitivity: intervals with the first 10 and 20 runs only (paper design, cost)
    for reps in (10, 20):
        sub = frames[(frames.design == "paper") & (frames.rep < reps)]
        for sc, part in sub.groupby("scenario", sort=False):
            x = paired_interval(part, REFERENCE, "cost_Balanced")
            rows.append(x[x.policy != REFERENCE].assign(design=f"paper, first {reps} runs", scenario=sc, against=REFERENCE))
    diffs = pd.concat(rows, ignore_index=True)
    diffs.round(3).to_csv(OUT / "main_differences.csv", index=False, lineterminator="\n")
    del frames, blocks

    # ------------------------------------------------------------ part 3: the 103 near-equal calibration settings
    names = [n for n in STRATEGIES]
    results = Parallel(n_jobs=JOBS)(delayed(setting_job)(d, row._asdict(), REPS_SET, scales, names) for d in DESIGNS for row in near_equal.itertuples(index=False))
    stress = pd.DataFrame([r for out, _ in results for r in out])
    stress.round(3).to_csv(OUT / "settings103_differences.csv", index=False, lineterminator="\n")
    pd.concat([m for _, m in results]).round(3).to_csv(OUT / "settings103_means.csv", index=False, lineterminator="\n")
    counts = []
    for (d, n, metric), part in stress.groupby(["design", "policy", "metric"], sort=False):
        counts.append({"design": d, "policy": n, "metric": metric, "settings": len(part), "clearly_better": int((part.ci_high < 0).sum()),
                       "no_clear_difference": int(((part.ci_low <= 0) & (part.ci_high >= 0)).sum()), "clearly_worse": int((part.ci_low > 0).sum()),
                       "median_difference": part.difference.median(), "lowest": part.difference.min(), "highest": part.difference.max()})
    counts = pd.DataFrame(counts)
    counts.round(2).to_csv(OUT / "settings103_counts.csv", index=False, lineterminator="\n")

    # ------------------------------------------------------------ print
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 500, "display.max_colwidth", 40)
    for d in DESIGNS:
        print(f"\n=== {d}")
        print(summary[summary.design == d].pivot_table(index="policy", columns="scenario", values=["cost_Balanced"], sort=False).round(1).to_string())
        print(summary[summary.design == d].pivot_table(index="policy", columns="scenario", values=["mean_wait", "idle_min", "overtime_min"], sort=False).round(1).to_string())
    diffs["txt"] = diffs.apply(lambda r: f"{r.difference:+.1f} ({r.ci_low:+.1f} to {r.ci_high:+.1f})", axis=1)
    show = diffs[(diffs.against == REFERENCE) & (diffs.metric == "cost_Balanced")]
    print(show.pivot_table(index=["design", "policy"], columns="scenario", values="txt", aggfunc="first", sort=False).to_string())
    print(counts[counts.metric == "cost_Balanced"].to_string(index=False))
    print(mc.groupby("design").mc_se_cost.describe().round(2).to_string())
