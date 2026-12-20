"""Item 1: what happens when patients book one at a time?

Every schedule so far assumed the whole list is known in advance. Real patients book gradually, so three things change:
  * Session size is not known. It is replaced by a forecast: the mean size of the last 10 sessions of the same kind (morning or afternoon).
  * Models that used session size are refitted with the forecast instead. Otherwise the settings are frozen.
  * A schedule can only add each new patient after the last. Equal slots become window / forecast size. The dome uses the patient's place in the forecast list.
Model A needs no change: one slot length after another never needed the list. Short visits first is impossible, because it reorders the full list.

Same method as Step 5: slot scales are chosen on Q4 2018, averaged over the two baselines. 2019 results are exploratory.
"""
from shared import *  # noqa: F403
from joblib import Parallel, delayed
from xgboost import XGBRegressor

REPS, SET_REPS = 40, 10
CUR_ONLINE, TUNED_ONLINE, C_ONLINE, C60_ONLINE, DOME_ONLINE = "Current, one at a time", "Equal slots, one at a time", "Model C, one at a time", "Model C 60th percentile, one at a time", "Model C dome, one at a time"
SHAPE_ONLINE, SHAPE_FULL = "Model C tuned shape, one at a time", "Model C: tuned shape"
ONLINE = [CUR_ONLINE, TUNED_ONLINE, C_ONLINE, C60_ONLINE, DOME_ONLINE, SHAPE_ONLINE]
FULL = [CURRENT, TUNED, MODEL_A, MODEL_C, MODEL_C60, DOME, SHAPE_FULL]
tuned = json.loads((OUT / "item5_chosen.json").read_text())         # run item 5 first
SHAPE = (tuned["edge"], tuned["peak"], tuned["centre"])

# ---------------------------------------------------------------- forecast the size, refit the models
data, X = visit_table()
sessions = pd.read_csv(ROOT / "data/processed/sessions.csv").set_index("session").sort_index()
forecast = sessions.groupby("am_pm").n_all.transform(lambda s: s.shift().rolling(10, min_periods=1).mean()).fillna(sessions.n_all[sessions.split == "train"].mean())
print("mean error of the size forecast, 2019:", round((forecast - sessions.n_all)[sessions.split == "test"].abs().mean(), 2), flush=True)
X_online = X.copy()
X_online["session_size"] = data.session.map(forecast).to_numpy()
y = data.serv_time_min.to_numpy()
v3 = data.in_v3_measurement_aware.to_numpy()
split, block = data.split.to_numpy(), data.rolling_block.to_numpy()


def online_predictions(fit, target):
    fit = fit & v3
    frame = data.loc[target, ["record_id", "session", "position", "in_v3_measurement_aware", "serv_time_min"]].reset_index(drop=True)
    frame["pred_a"] = np.median(y[fit])
    frame["pred_median"] = XGBRegressor(**XGB).fit(X_online[fit], y[fit]).predict(X_online[target])
    frame["pred_mean"] = XGBRegressor(**{**XGB, "objective": "reg:squarederror"}).fit(X_online[fit], y[fit]).predict(X_online[target])
    frame["pred_q60"] = XGBRegressor(**{**XGB, "objective": "reg:quantileerror", "quantile_alpha": 0.6}).fit(X_online[fit], y[fit]).predict(X_online[target])
    return frame


q4_table = online_predictions((split == "train") & (block <= 3), (split == "train") & (block == 4))
test_table = online_predictions(split == "train", split == "test")
frozen = pd.read_csv(ROOT / "07_final_test/results/predictions.csv")
check = test_table.merge(frozen[["record_id", "pred_c", "pred_mean", "pred_a"]], on="record_id", suffixes=("", "_frozen"))
check = check[check.in_v3_measurement_aware]
accuracy = pd.DataFrame([{"prediction": "Model A", "MAE": (check.pred_a_frozen - check.serv_time_min).abs().mean()}, {"prediction": "Model C, size known", "MAE": (check.pred_c - check.serv_time_min).abs().mean()},
                         {"prediction": "Model C, size forecast", "MAE": (check.pred_median - check.serv_time_min).abs().mean()}])
accuracy.round(3).to_csv(OUT / "item1_accuracy.csv", index=False, lineterminator="\n")
print(accuracy.round(3).to_string(index=False), flush=True)


def frames(table):
    return {s: g.sort_values("position") for s, g in table.groupby("session")}


def online_times(name, scale, predicted, n_hat):
    n = len(predicted)
    if name == CUR_ONLINE:
        slots = np.full(n, 190 / n_hat)
    elif name == TUNED_ONLINE:
        slots = np.full(n, 190 * scale / n_hat)
    elif name == C_ONLINE:
        slots = predicted.pred_mean.to_numpy(float) * scale
    elif name == C60_ONLINE:
        slots = predicted.pred_q60.to_numpy(float) * scale
    elif name == SHAPE_ONLINE:
        slots = predicted.pred_mean.to_numpy(float) * scale * dome_profile((np.arange(n) + 0.5) / n_hat, *SHAPE)
    else:
        slots = predicted.pred_mean.to_numpy(float) * scale * dome_profile((np.arange(n) + 0.5) / n_hat)
    return np.concatenate([[0.0], np.cumsum(slots)[:-1]])


def run_online(world, predictions, name, scale, scenario, session, rep):
    n = world.sessions[session]["n"]
    return queue_row(world, np.arange(n), online_times(name, scale, predictions[session], forecast[session]), scenario, session, rep, predictions[session])


# ---------------------------------------------------------------- scales on Q4 2018
q4_ids, _, q4_world, _ = load("q4")
q4_predictions = frames(q4_table)


def tune(name, scale, scenario):
    frame = add_costs(pd.DataFrame([run_online(q4_world, q4_predictions, name, scale, scenario, s, r) for s in q4_ids for r in range(REPS)]))
    return {"policy": name, "scale": scale, "scenario": scenario, "cost": frame.cost_Balanced.mean()}


grid = pd.DataFrame(Parallel(n_jobs=JOBS)(delayed(tune)(n, float(k), b) for n in ONLINE[1:] for k in SCALES for b in ["Calibrated: leaning late", "Staff-informed: early"]))
grid.round(3).to_csv(OUT / "item1_scale_grid.csv", index=False, lineterminator="\n")
average = grid.groupby(["policy", "scale"], sort=False).cost.mean().reset_index()
chosen = average.loc[average.groupby("policy", sort=False).cost.idxmin()].set_index("policy").scale.to_dict()
chosen[CUR_ONLINE] = 1.0
(OUT / "item1_chosen_scales.json").write_text(json.dumps(chosen, indent=2))
print(chosen, flush=True)
assert all(0.70 < v < 1.55 for k, v in chosen.items()), "a chosen scale sits at the edge of the range"

# ---------------------------------------------------------------- 2019
ids, full_predictions, world, _ = load("2019")
test_predictions = frames(test_table)


def run_full_shape(session, rep, scenario):
    predicted = full_predictions[session]
    n = len(predicted)
    slots = predicted.pred_mean.to_numpy(float) * tuned["scale"] * dome_profile((np.arange(n) + 0.5) / n, *SHAPE)
    return queue_row(world, np.arange(n), np.concatenate([[0.0], np.cumsum(slots)[:-1]]), scenario, session, rep, predicted)


def frame_for(name, scenario):
    if name in ONLINE:
        rows = [run_online(world, test_predictions, name, chosen[name], scenario, s, r) for s in ids for r in range(REPS)]
    elif name == SHAPE_FULL:
        rows = [run_full_shape(s, r, scenario) for s in ids for r in range(REPS)]
    else:
        rows = [run_frozen(world, full_predictions, name, scenario, s, r) for s in ids for r in range(REPS)]
    return add_costs(pd.DataFrame(rows)).assign(policy=name, scenario=scenario)


all_frames = pd.concat(Parallel(n_jobs=JOBS)(delayed(frame_for)(n, s) for n in [*FULL, *ONLINE] for s in SCENARIOS))
all_frames.groupby(["scenario", "policy"], sort=False)[["mean_wait", "idle_min", "overtime_min", "cost_Balanced", "first_wait", "long_wait"]].mean().round(2).to_csv(OUT / "item1_summary.csv", lineterminator="\n")
rows = []
for scenario, part in all_frames.groupby("scenario", sort=False):
    d = paired_interval(part, MODEL_A, "cost_Balanced")
    rows.append(d[d.policy != MODEL_A].assign(scenario=scenario, against=MODEL_A))
    for online, full in [(CUR_ONLINE, CURRENT), (TUNED_ONLINE, TUNED), (C_ONLINE, MODEL_C), (C60_ONLINE, MODEL_C60), (DOME_ONLINE, DOME), (SHAPE_ONLINE, SHAPE_FULL)]:
        d = paired_interval(part[part.policy.isin([online, full])], full, "cost_Balanced")
        rows.append(d[d.policy == online].assign(scenario=scenario, against=full))
differences = pd.concat(rows)
differences.round(2).to_csv(OUT / "item1_differences.csv", index=False, lineterminator="\n")


# ---------------------------------------------------------------- the dome, one at a time, across the 103 settings
def one_setting(row):
    import policies
    key = f"setting {row.setting}"
    policies.SCENARIOS[key] = (float(row.mu), float(row.sd))
    a = add_costs(pd.DataFrame([run_frozen(world, full_predictions, MODEL_A, key, s, r) for s in ids for r in range(SET_REPS)])).assign(policy=MODEL_A)
    results = []
    for name in [SHAPE_ONLINE, DOME_ONLINE, C60_ONLINE]:
        b = add_costs(pd.DataFrame([run_online(world, test_predictions, name, chosen[name], key, s, r) for s in ids for r in range(SET_REPS)])).assign(policy=name)
        d = paired_interval(pd.concat([a, b]), MODEL_A, "cost_Balanced", n_boot=1000)
        d = d[d.policy == name].iloc[0]
        results.append({"setting": row.setting, "policy": name, "against": MODEL_A, "metric": "cost_Balanced", "difference": d.difference, "ci_low": d.ci_low, "ci_high": d.ci_high})
    return results


stress = pd.DataFrame([r for part in Parallel(n_jobs=JOBS)(delayed(one_setting)(row) for row in near_equal.itertuples(index=False)) for r in part])
stress_summary = clear_counts(stress)
stress_summary.round(2).to_csv(OUT / "item1_all_settings.csv", index=False, lineterminator="\n")
pd.set_option("display.width", 200, "display.max_columns", 30, "display.max_rows", 200, "display.max_colwidth", 50)
print(pd.read_csv(OUT / "item1_summary.csv").pivot_table(index="policy", columns="scenario", values="cost_Balanced", sort=False).round(0).to_string())
differences["txt"] = differences.apply(lambda r: f"{r.difference:.0f} ({r.ci_low:.0f} to {r.ci_high:.0f})", axis=1)
print(differences.pivot_table(index=["against", "policy"], columns="scenario", values="txt", aggfunc="first", sort=False).to_string())
print(stress_summary.round(1).to_string(index=False))
