"""Check 4b: the shape search for Model A and first visit x cancer ended at its edge (peak 1.6), so it is widened here,
as Step 8 item 5 did when its first search ended at a limit. Same method: 2018 Q2-Q4, 10 runs, two baselines.

If a better shape is found, the 2019 test and the 103-setting check are re-run for these two policies, against Model A and
the frozen tuned-shape Model C. Results are written with the suffix _widened; rq3_chosen_shapes.json is updated
(the first version is kept as rq3_chosen_shapes_first_search.json).
"""
import shutil

from common6 import *  # noqa: F403
from joblib import Parallel, delayed  # noqa: E402

REPS_SHAPE, REPS_TEST, REPS_SET = 10, 40, 10
EDGES, PEAKS, CENTRES, SHAPE_SCALES = [0.7, 0.8, 0.9, 1.0], [1.6, 1.8, 2.0, 2.2, 2.5, 3.0], [0.25, 0.35, 0.5], [0.9, 0.95, 1.0, 1.05, 1.1]
NAMES = {"Model A: tuned shape": "pred_a", "First visit x cancer: tuned shape": "pred_rule"}
MODEL_A_NAME, C_TUNED = "Model A: one slot length", "Model C: tuned shape (Step 8, frozen)"

rolling = pd.read_csv(OUT / "rolling_predictions_2018_extended.csv")
tune = rolling[rolling.rolling_block >= 2]
tune_ids = sorted(tune.session.unique())
tune_pred = {s: g.sort_values("position") for s, g in tune.groupby("session")}
tune_world = World(sessions=tune_ids)
test = pd.read_csv(OUT / "predictions_2019_extended.csv")
ids = sorted(test.session.unique())
test_pred = {s: g.sort_values("position") for s, g in test.groupby("session")}
world = World(sessions=ids)


def slots_for(predicted, column, scale, shape=None):
    values = predicted[column].to_numpy(float)
    if shape is None:
        return values * scale
    n = len(values)
    return values * scale * dome_profile((np.arange(n) + 0.5) / n, *shape)


def run_many(world_, pred, sess, reps, column, scale, shape, mu, sd):
    return balanced(pd.DataFrame([simulate(world_, s, r, slots_for(pred[s], column, scale, shape), mu, sd) for s in sess for r in range(reps)]))


def shape_row(name, edge, peak, centre, scale):
    costs = {}
    for scenario in BASELINES:
        mu, sd = SCENARIOS[scenario]
        costs[scenario] = run_many(tune_world, tune_pred, tune_ids, REPS_SHAPE, NAMES[name], scale, (edge, peak, centre), mu, sd).cost_Balanced.mean()
    return {"policy": name, "edge": edge, "peak": peak, "centre": centre, "scale": scale, **costs, "cost": sum(costs.values()) / 2}


jobs = [(n, e, p, c, k) for n in NAMES for e in EDGES for p in PEAKS for c in CENTRES for k in SHAPE_SCALES]
print("extra shape settings:", len(jobs), flush=True)
extra = pd.DataFrame(Parallel(n_jobs=JOBS)(delayed(shape_row)(*j) for j in jobs))
first = pd.read_csv(OUT / "rq3_shape_grid.csv")
grid = pd.concat([first[first.policy.isin(NAMES)], extra]).drop_duplicates(["policy", "edge", "peak", "centre", "scale"]).sort_values("cost")
grid.round(2).to_csv(OUT / "rq3_shape_grid_widened.csv", index=False, lineterminator="\n")

chosen_path = OUT / "rq3_chosen_shapes.json"
if not (OUT / "rq3_chosen_shapes_first_search.json").exists():
    shutil.copy(chosen_path, OUT / "rq3_chosen_shapes_first_search.json")
chosen = json.loads((OUT / "rq3_chosen_shapes_first_search.json").read_text())
for name, part in grid.groupby("policy", sort=False):
    top = part.iloc[0]
    edge_hit = top.peak == max(PEAKS) or top.scale in (min(SHAPE_SCALES), max(SHAPE_SCALES)) or top.edge == min(EDGES)
    chosen["shapes"][name].update({"edge": float(top.edge), "peak": float(top.peak), "centre": float(top.centre), "scale": float(top.scale), "tuning_cost": float(top.cost),
                                   "at_search_edge": bool(edge_hit), "search": "widened"})
chosen_path.write_text(json.dumps(chosen, indent=2))
print(json.dumps({k: chosen["shapes"][k] for k in NAMES}, indent=1), flush=True)

POLICY = {MODEL_A_NAME: ("pred_a", chosen["plain_scales"][MODEL_A_NAME], None), C_TUNED: ("pred_mean", TUNED_SHAPE["scale"], SHAPE)}
for name, column in NAMES.items():
    s = chosen["shapes"][name]
    POLICY[name] = (column, s["scale"], (s["edge"], s["peak"], s["centre"]))


def test_frame(name, scenario, mu, sd, reps):
    column, scale, shape = POLICY[name]
    return run_many(world, test_pred, ids, reps, column, scale, shape, mu, sd).assign(policy=name, scenario=scenario)


frames = pd.concat(Parallel(n_jobs=JOBS)(delayed(test_frame)(n, sc, *SCENARIOS[sc], REPS_TEST) for n in POLICY for sc in SCENARIOS))
cols = ["booked_min", "mean_wait", "mean_wait_from_arrival", "idle_min", "overtime_min", "cost_Balanced", "cost_from_arrival", "first_wait"]
summary = frames.groupby(["scenario", "policy"], sort=False)[cols].mean()
summary.round(2).to_csv(OUT / "rq3_2019_summary_widened.csv", lineterminator="\n")
rows = []
for scenario, part in frames.groupby("scenario", sort=False):
    for metric in ["cost_Balanced", "mean_wait", "cost_from_arrival"]:
        for ref in [MODEL_A_NAME, C_TUNED]:
            d = paired_interval(part, ref, metric)
            rows.append(d[d.policy != ref].assign(scenario=scenario, against=ref))
diffs = pd.concat(rows)
diffs.round(2).to_csv(OUT / "rq3_2019_differences_widened.csv", index=False, lineterminator="\n")


def one_setting(row):
    part = pd.concat([test_frame(n, f"setting {row.setting}", float(row.mu), float(row.sd), REPS_SET) for n in POLICY])
    out = []
    for ref in [MODEL_A_NAME, C_TUNED]:
        d = paired_interval(part, ref, "cost_Balanced", n_boot=1000)
        for r in d[d.policy != ref].itertuples(index=False):
            out.append({"setting": row.setting, "policy": r.policy, "against": ref, "metric": "cost_Balanced", "difference": r.difference, "ci_low": r.ci_low, "ci_high": r.ci_high})
    return out


stress = pd.DataFrame([r for part in Parallel(n_jobs=JOBS)(delayed(one_setting)(row) for row in near_equal.itertuples(index=False)) for r in part])
stress.round(3).to_csv(OUT / "rq3_all_settings_widened.csv", index=False, lineterminator="\n")
counts = clear_counts(stress)
counts.round(2).to_csv(OUT / "rq3_all_settings_summary_widened.csv", index=False, lineterminator="\n")

pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 200, "display.max_colwidth", 50)
print(grid.groupby("policy").head(5).round(1).to_string(index=False))
print(summary.round(1).to_string())
diffs["txt"] = diffs.apply(lambda r: f"{r.difference:+.1f} ({r.ci_low:+.1f} to {r.ci_high:+.1f})", axis=1)
print(diffs[diffs.metric == "cost_Balanced"].pivot_table(index=["against", "policy"], columns="scenario", values="txt", aggfunc="first", sort=False).to_string())
print(counts.round(1).to_string(index=False))
