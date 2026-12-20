"""Item 5: can the slot shape be tuned, instead of set by hand?

The dome's shape was set in advance. Here three things are searched on 2018 only: how short the first and last slots are (edge), how long the middle slots are (peak), and where the peak sits (centre).
A flat shape is in the search, so tuning can decide that no shape is best. Slot scale is searched at the same time.
Tuned on Q2 to Q4 2018 (each session predicted by models fitted on earlier quarters), averaged over the two baselines. Then 2019, reported as exploratory, under both duration rules and across the 103 settings.
"""
from shared import *  # noqa: F403
from joblib import Parallel, delayed

REPS, TEST_REPS, SET_REPS = 10, 40, 10
EDGES, PEAKS, CENTRES, TRY_SCALES = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 1.0], [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8], [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.5, 0.65], [0.9, 0.95, 1.0, 1.05, 1.1]
TUNED_SHAPE = "Model C: tuned shape"

rolling = pd.read_csv(ROOT / "03_models/rolling_predictions_2018.csv")
rolling = rolling[rolling.rolling_block >= 2]       # quarter 1 has no earlier data to predict from
assert rolling.pred_mean.notna().all()
tune_ids = sorted(rolling.session.unique().tolist())
tune_predictions = {s: g.sort_values("position") for s, g in rolling.groupby("session")}
tune_world = World(sessions=tune_ids)
print("tuning sessions:", len(tune_ids), flush=True)


def shaped_times(predicted, shape, scale):
    edge, peak, centre = shape
    n = len(predicted)
    slots = predicted.pred_mean.to_numpy(float) * scale * dome_profile((np.arange(n) + 0.5) / n, edge, peak, centre)
    return np.concatenate([[0.0], np.cumsum(slots)[:-1]])


def run_shape(world, predictions, shape, scale, scenario, session, rep):
    n = world.sessions[session]["n"]
    return queue_row(world, np.arange(n), shaped_times(predictions[session], shape, scale), scenario, session, rep, predictions[session])


def grid_row(edge, peak, centre, scale):
    costs = {}
    for scenario in ["Calibrated: leaning late", "Staff-informed: early"]:
        costs[scenario] = add_costs(pd.DataFrame([run_shape(tune_world, tune_predictions, (edge, peak, centre), scale, scenario, s, r) for s in tune_ids for r in range(REPS)])).cost_Balanced.mean()
    return {"edge": edge, "peak": peak, "centre": centre, "scale": scale, **costs, "cost": sum(costs.values()) / 2}


grid = pd.DataFrame(Parallel(n_jobs=JOBS)(delayed(grid_row)(e, p, c, k) for e in EDGES for p in PEAKS for c in CENTRES for k in TRY_SCALES if p >= e))
grid = grid.sort_values("cost")
grid.round(2).to_csv(OUT / "item5_grid.csv", index=False, lineterminator="\n")
pd.set_option("display.width", 200, "display.max_columns", 30, "display.max_rows", 200, "display.max_colwidth", 50)
print(grid.head(8).round(1).to_string(index=False), flush=True)
top = grid.iloc[0]
SHAPE, SCALE = (float(top.edge), float(top.peak), float(top.centre)), float(top.scale)
assert EDGES[0] < SHAPE[0] and SHAPE[1] < PEAKS[-1] and CENTRES[0] < SHAPE[2] and TRY_SCALES[0] < SCALE < TRY_SCALES[-1], ("the chosen shape sits at the edge of the search", SHAPE, SCALE)
fixed_cost = grid[(grid.edge == 0.85) & (grid.peak == 1.3) & (grid.centre == 0.5)].cost.min()
flat_cost = grid[(grid.edge == 1.0) & (grid.peak == 1.0) & (grid.centre == 0.5)].cost.min()
(OUT / "item5_chosen.json").write_text(json.dumps({"edge": SHAPE[0], "peak": SHAPE[1], "centre": SHAPE[2], "scale": SCALE, "tuning_cost": float(top.cost), "hand_set_dome_cost": float(fixed_cost), "flat_cost": float(flat_cost)}, indent=2))
print("chosen", SHAPE, SCALE, "cost", round(top.cost, 1), "hand-set dome", round(fixed_cost, 1), "flat", round(flat_cost, 1), flush=True)

ids, predictions, world, _ = load("2019")
recorded_world = load("2019", keep_recorded=True)[2]
WORLDS = {"Main rule": world, "Recorded durations": recorded_world}


def frame_for(name, scenario, rule):
    target = WORLDS[rule]
    if name == TUNED_SHAPE:
        rows = [run_shape(target, predictions, SHAPE, SCALE, scenario, s, r) for s in ids for r in range(TEST_REPS)]
    else:
        rows = [run_frozen(target, predictions, name, scenario, s, r) for s in ids for r in range(TEST_REPS)]
    return add_costs(pd.DataFrame(rows)).assign(policy=name, scenario=scenario, rule=rule)


frames = pd.concat(Parallel(n_jobs=JOBS)(delayed(frame_for)(n, s, r) for n in [MODEL_A, MODEL_C, DOME, TUNED_SHAPE] for s in SCENARIOS for r in WORLDS))
frames.groupby(["rule", "scenario", "policy"], sort=False)[["mean_wait", "idle_min", "overtime_min", "cost_Balanced", "first_wait", "long_wait"]].mean().round(2).to_csv(OUT / "item5_summary.csv", lineterminator="\n")
rows = []
for (rule, scenario), part in frames.groupby(["rule", "scenario"], sort=False):
    for against in [MODEL_A, DOME]:
        d = paired_interval(part, against, "cost_Balanced")
        rows.append(d[d.policy == TUNED_SHAPE].assign(rule=rule, scenario=scenario, against=against))
differences = pd.concat(rows)
differences.round(2).to_csv(OUT / "item5_differences.csv", index=False, lineterminator="\n")


def one_setting(row):
    import policies
    key = f"setting {row.setting}"
    policies.SCENARIOS[key] = (float(row.mu), float(row.sd))
    a = add_costs(pd.DataFrame([run_frozen(world, predictions, MODEL_A, key, s, r) for s in ids for r in range(SET_REPS)])).assign(policy=MODEL_A)
    b = add_costs(pd.DataFrame([run_shape(world, predictions, SHAPE, SCALE, key, s, r) for s in ids for r in range(SET_REPS)])).assign(policy=TUNED_SHAPE)
    d = paired_interval(pd.concat([a, b]), MODEL_A, "cost_Balanced", n_boot=1000)
    d = d[d.policy == TUNED_SHAPE].iloc[0]
    return {"setting": row.setting, "policy": TUNED_SHAPE, "against": MODEL_A, "metric": "cost_Balanced", "difference": d.difference, "ci_low": d.ci_low, "ci_high": d.ci_high}


stress = clear_counts(pd.DataFrame(Parallel(n_jobs=JOBS)(delayed(one_setting)(row) for row in near_equal.itertuples(index=False))))
stress.round(2).to_csv(OUT / "item5_all_settings.csv", index=False, lineterminator="\n")
print(pd.read_csv(OUT / "item5_summary.csv").pivot_table(index=["rule", "policy"], columns="scenario", values="cost_Balanced", sort=False).round(0).to_string())
differences["txt"] = differences.apply(lambda r: f"{r.difference:.0f} ({r.ci_low:.0f} to {r.ci_high:.0f})", axis=1)
print(differences.pivot_table(index=["rule", "against"], columns="scenario", values="txt", aggfunc="first", sort=False).to_string())
print(stress.round(1).to_string(index=False))
