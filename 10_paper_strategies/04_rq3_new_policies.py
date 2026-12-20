"""Check 4: RQ3 (scheduling) with the extra grouping models, and with the slot shape given to models without ML.

Plain slots (slot = prediction x scale, patients in recorded order). Scale chosen on Q4 2018 exactly as in Step 5:
  scales 0.70-1.55, 40 runs, lowest balanced cost averaged over the two Step 4 baselines.
  New: Model B K=3, first visit only, first visit x cancer. Model A and Model B K=4 are re-chosen as a reproduction check.

Shaped slots (short at the edges, longer in the middle). For a fair test of "is the gain from the model or from the shape?",
  Model A, first visit x cancer and Model C each get their own shape and scale, searched the same way on 2018 Q2-Q4
  (10 runs, two baselines), as Step 8 item 5 did for Model C. The grid is a little smaller than item 5's and includes a flat shape.
  The frozen Step 8 tuned shape for Model C is kept as the reference.

Then 2019 (exploratory: 2019 was used on 2 November) under the four arrival patterns with 40 runs, and every policy against
Model A across the 103 well-fitting settings from Step 4 (10 runs each).
"""
from common6 import *  # noqa: F403
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

REPS_Q4, REPS_SHAPE, REPS_TEST, REPS_SET = 40, 10, 40, 10
EDGES, PEAKS, CENTRES, SHAPE_SCALES = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0], [1.0, 1.2, 1.4, 1.6], [0.25, 0.35, 0.5], [0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15]
facts = pd.read_csv(ROOT / "data/processed/consultations.csv", keep_default_na=False, na_values=[""]).set_index("record_id")[["first_visit", "any_cancer"]]

rolling = pd.read_csv(OUT / "rolling_predictions_2018_extended.csv")
q4 = rolling[rolling.rolling_block == 4]
q4_ids = sorted(q4.session.unique())
q4_pred = {s: g.sort_values("position") for s, g in q4.groupby("session")}
q4_world = World(sessions=q4_ids)
tune = rolling[rolling.rolling_block >= 2]
tune_ids = sorted(tune.session.unique())
tune_pred = {s: g.sort_values("position") for s, g in tune.groupby("session")}
tune_world = World(sessions=tune_ids)
test = pd.read_csv(OUT / "predictions_2019_extended.csv")
ids = sorted(test.session.unique())
test_pred = {s: g.sort_values("position") for s, g in test.groupby("session")}
world = World(sessions=ids)

PLAIN = {"Model A: one slot length": "pred_a", "Model B, K=4: group slots": "pred_b", "Model B, K=3: group slots": "pred_b3",
         "First visit only: group slots": "pred_fv", "First visit x cancer: group slots": "pred_rule", "Model C: individual slots": "pred_mean"}
SHAPED = {"Model A: tuned shape": "pred_a", "First visit x cancer: tuned shape": "pred_rule", "Model C: tuned shape (same search)": "pred_mean"}
FROZEN_SCALES = {"Model A: one slot length": scales["Model A: one slot length"], "Model B, K=4: group slots": scales["Model B: group slots"],
                 "Model C: individual slots": scales["Model C: individual slots"]}
C_TUNED = "Model C: tuned shape (Step 8, frozen)"
MODEL_A_NAME = "Model A: one slot length"


def slots_for(predicted, column, scale, shape=None):
    values = predicted[column].to_numpy(float)
    if shape is None:
        return values * scale
    n = len(values)
    return values * scale * dome_profile((np.arange(n) + 0.5) / n, *shape)


def run_many(world_, pred, sess, reps, column, scale, shape, mu, sd, no_early_start=False):
    return balanced(pd.DataFrame([simulate(world_, s, r, slots_for(pred[s], column, scale, shape), mu, sd, no_early_start) for s in sess for r in range(reps)]))


# ---------------------------------------------------------------- part 1: plain slot scales on Q4 2018
def q4_row(name, scale, scenario):
    mu, sd = SCENARIOS[scenario]
    f = run_many(q4_world, q4_pred, q4_ids, REPS_Q4, PLAIN[name], scale, None, mu, sd)
    return {"policy": name, "scale": scale, "scenario": scenario, "cost": f.cost_Balanced.mean(), "mean_wait": f.mean_wait.mean(), "booked_min": f.booked_min.mean()}


names_q4 = [n for n in PLAIN if n != "Model C: individual slots"]
q4_grid = pd.DataFrame(Parallel(n_jobs=JOBS)(delayed(q4_row)(n, float(k), b) for n in names_q4 for k in SCALES for b in BASELINES))
q4_grid.round(3).to_csv(OUT / "rq3_q4_scale_grid.csv", index=False, lineterminator="\n")
avg = q4_grid.groupby(["policy", "scale"], sort=False).cost.mean().reset_index()
chosen = avg.loc[avg.groupby("policy", sort=False).cost.idxmin()].set_index("policy").scale.to_dict()
print("Q4 scales:", chosen, "| frozen:", FROZEN_SCALES, flush=True)
for name, frozen_scale in FROZEN_SCALES.items():
    if name in chosen:
        assert abs(chosen[name] - frozen_scale) < 1e-9, ("reproduction check failed", name, chosen[name], frozen_scale)
chosen["Model C: individual slots"] = FROZEN_SCALES["Model C: individual slots"]

# ---------------------------------------------------------------- part 2: shape and scale for the shaped policies, 2018 Q2-Q4
def shape_row(name, edge, peak, centre, scale):
    costs = {}
    for scenario in BASELINES:
        mu, sd = SCENARIOS[scenario]
        costs[scenario] = run_many(tune_world, tune_pred, tune_ids, REPS_SHAPE, SHAPED[name], scale, (edge, peak, centre), mu, sd).cost_Balanced.mean()
    return {"policy": name, "edge": edge, "peak": peak, "centre": centre, "scale": scale, **costs, "cost": sum(costs.values()) / 2}


jobs = [(n, e, p, c, k) for n in SHAPED for e in EDGES for p in PEAKS for c in CENTRES for k in SHAPE_SCALES if p >= e and not (e == 1.0 and p == 1.0 and c != 0.5)]
print("shape settings:", len(jobs), flush=True)
shape_grid = pd.DataFrame(Parallel(n_jobs=JOBS)(delayed(shape_row)(*j) for j in jobs)).sort_values("cost")
shape_grid.round(2).to_csv(OUT / "rq3_shape_grid.csv", index=False, lineterminator="\n")
shapes = {}
for name, part in shape_grid.groupby("policy", sort=False):
    top = part.iloc[0]
    flat = part[(part.edge == 1.0) & (part.peak == 1.0)].cost.min()
    shapes[name] = {"edge": float(top.edge), "peak": float(top.peak), "centre": float(top.centre), "scale": float(top.scale), "tuning_cost": float(top.cost), "flat_cost": float(flat),
                    "at_search_edge": bool(top.scale in (SHAPE_SCALES[0], SHAPE_SCALES[-1]) or top.edge == EDGES[0] or top.peak == PEAKS[-1])}
(OUT / "rq3_chosen_shapes.json").write_text(json.dumps({"plain_scales": chosen, "shapes": shapes}, indent=2))
print(json.dumps(shapes, indent=1), flush=True)

# ---------------------------------------------------------------- policy table for the tests
POLICY = {name: ("plain", PLAIN[name], chosen[name], None) for name in PLAIN}
for name, s in shapes.items():
    POLICY[name] = ("shaped", SHAPED[name], s["scale"], (s["edge"], s["peak"], s["centre"]))
POLICY[C_TUNED] = ("shaped", "pred_mean", TUNED_SHAPE["scale"], SHAPE)


def test_frame(name, scenario, mu=None, sd=None, reps=REPS_TEST, no_early_start=False):
    _, column, scale, shape = POLICY[name]
    if mu is None:
        mu, sd = SCENARIOS[scenario]
    return run_many(world, test_pred, ids, reps, column, scale, shape, mu, sd, no_early_start).assign(policy=name, scenario=scenario)


if __name__ == "__main__":
    # ------------------------------------------------------------ part 3: 2019 under the four arrival patterns
    frames = pd.concat(Parallel(n_jobs=JOBS)(delayed(test_frame)(n, sc) for n in POLICY for sc in SCENARIOS))
    cols = ["booked_min", "mean_wait", "mean_wait_from_arrival", "idle_min", "overtime_min", "cost_Balanced", "cost_from_arrival", "first_wait", "started_early_pct"]
    summary = frames.groupby(["scenario", "policy"], sort=False)[cols].mean()
    summary.round(2).to_csv(OUT / "rq3_2019_summary.csv", lineterminator="\n")
    rows = []
    for scenario, part in frames.groupby("scenario", sort=False):
        for metric in ["cost_Balanced", "mean_wait", "cost_from_arrival"]:
            for ref in [MODEL_A_NAME, C_TUNED]:
                d = paired_interval(part, ref, metric)
                rows.append(d[d.policy != ref].assign(scenario=scenario, against=ref))
    diffs = pd.concat(rows)
    diffs.round(2).to_csv(OUT / "rq3_2019_differences.csv", index=False, lineterminator="\n")

    # ------------------------------------------------------------ part 4: across the 103 well-fitting settings
    def one_setting(row):
        part = pd.concat([test_frame(n, f"setting {row.setting}", float(row.mu), float(row.sd), REPS_SET) for n in POLICY])
        out = []
        for ref in [MODEL_A_NAME, C_TUNED]:
            d = paired_interval(part, ref, "cost_Balanced", n_boot=1000)
            for r in d[d.policy != ref].itertuples(index=False):
                out.append({"setting": row.setting, "policy": r.policy, "against": ref, "metric": "cost_Balanced", "difference": r.difference, "ci_low": r.ci_low, "ci_high": r.ci_high})
        return out

    settings = Parallel(n_jobs=JOBS)(delayed(one_setting)(row) for row in near_equal.itertuples(index=False))
    stress = pd.DataFrame([r for part in settings for r in part])
    stress.round(3).to_csv(OUT / "rq3_all_settings.csv", index=False, lineterminator="\n")
    counts = clear_counts(stress)
    counts.round(2).to_csv(OUT / "rq3_all_settings_summary.csv", index=False, lineterminator="\n")

    # ------------------------------------------------------------ figure: balanced cost against Model A, 2019
    INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3de"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    show = diffs[(diffs.metric == "cost_Balanced") & (diffs.against == MODEL_A_NAME)]
    order = [n for n in POLICY if n != MODEL_A_NAME]
    fig, axes = plt.subplots(1, 4, figsize=(12, 4.2), sharey=True)
    for ax, scenario in zip(axes, SCENARIOS):
        part = show[show.scenario == scenario].set_index("policy").loc[order]
        yv = np.arange(len(order))[::-1]
        colours = ["#2a78d6" if "shape" in n else "#eb6834" for n in order]
        ax.axvline(0, color=MUTED, lw=1)
        ax.hlines(yv, part.ci_low, part.ci_high, color=colours, lw=2)
        ax.scatter(part.difference, yv, color=colours, s=36, zorder=3, edgecolor="white", linewidth=1)
        ax.set_title(PATTERN_SHORT[scenario] + " arrivals", loc="left", fontsize=9.5, color=INK)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("Change in balanced cost vs Model A\n(min per session; below 0 is better)")
    axes[0].set_yticks(np.arange(len(order))[::-1])
    axes[0].set_yticklabels(order, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_rq3_against_model_a.png", dpi=200)

    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 200, "display.max_colwidth", 50)
    print(summary.round(1).to_string())
    diffs["txt"] = diffs.apply(lambda r: f"{r.difference:+.1f} ({r.ci_low:+.1f} to {r.ci_high:+.1f})", axis=1)
    print(diffs[diffs.metric == "cost_Balanced"].pivot_table(index=["against", "policy"], columns="scenario", values="txt", aggfunc="first", sort=False).to_string())
    print(counts.round(1).to_string(index=False))
