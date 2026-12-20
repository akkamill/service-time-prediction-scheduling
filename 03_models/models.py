"""Step 3a: tune and compare Models A, B and C on V3. 2018 sessions only.

Design, fixed before any result was seen:
  * 2019 is not loaded. The script keeps 2018 rows immediately after reading the file.
  * Tuning folds: fit Q1, validate Q2; fit Q1-Q2, validate Q3. Every setting and every model choice uses these.
  * Comparison quarter: Q4 2018, fit on Q1-Q3, never used to choose anything. Reported results come from here.
  * Models learn from V3 rows and are scored on V3 rows. V2 is the sensitivity check.
  * `position` is never a model input, because the schedule decides it. It appears once, to measure what is given up.
  * Model C is the method with the lowest tuning MAE, but a more complex method must beat plain XGBoost by more
    than 0.02 minutes, otherwise plain XGBoost is kept. Model B is the cluster method with the lowest tuning MAE.
  * The uncertainty comes from resampling whole sessions in Q4, with the same draws for each comparison.

Output: tables/*.csv, frozen_model_spec.json, and rolling 2018 predictions for later steps.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold, ParameterSampler
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

HERE = Path(__file__).resolve().parent
TAB = HERE / "tables"
TAB.mkdir(exist_ok=True)
SEED, N_BOOT, N_SEARCH = 42, 2000, 60
QUANTILES = [0.5, 0.6, 0.7, 0.8, 0.9]
COMPLEXITY_MARGIN = 0.02

data = pd.read_csv(HERE.parent / "data/processed/consultations.csv", keep_default_na=False, na_values=[""])
data = data[data.split == "train"].sort_values(["session", "position"]).reset_index(drop=True)
assert data.calendar_year.eq(2018).all() and data.rolling_block.notna().all()

y = data.serv_time_min.to_numpy()
block = data.rolling_block.to_numpy()
sessions = data.session.to_numpy()
v3, v2 = data.in_v3_measurement_aware.to_numpy(), data.in_v2_no_final.to_numpy()

visit = pd.DataFrame({
    "log_visit_no": np.log1p(data.visit_no.astype(float)), "first_visit": data.first_visit.astype(int),
    "episode_index": data.episode_index, "male": (data.gender == "M").astype(int), "main_cancer": data.main_cancer.astype(int),
    "secondary_cancer": data.secondary_cancer.astype(int), "afternoon": (data.am_pm == "afternoon").astype(int),
    "working_day": data.working_day.astype(int),
    **{f"addr_{a.replace(' ', '_')}": (data.address == a).astype(int) for a in ["In the city", "Out of city", "Out of province", "Unknown"]},
    **{f"day_{d}": (data.day_of_week == d).astype(int) for d in ["Tuesday", "Wednesday", "Friday", "Saturday"]}})


def history(version_col):
    """Patient history from strictly earlier records of this data version."""
    target = data.serv_time_min.where(data[version_col])
    grouped = target.groupby(data.patient_id)
    return pd.DataFrame({
        "hist_visits": data.groupby("patient_id").cumcount(),
        "hist_mean": grouped.transform(lambda s: s.shift().expanding().mean()),
        "hist_last": grouped.transform(lambda s: s.shift().ffill()),
        "hist_sessions_since": data.session - data.groupby("patient_id").session.shift()})


HIST = ["hist_visits", "hist_mean", "hist_last", "hist_sessions_since"]
frame = pd.concat([visit, history("in_v3_measurement_aware"), data[["session_size", "position"]]], axis=1)
MAIN = [*visit.columns, *HIST, "session_size"]
X = frame[MAIN]
CLUSTER_FEATURES = [*visit.columns, "hist_visits", "hist_mean"]

TUNING = [(block == 1, block == 2), (block <= 2, block == 3)]
FINAL_FIT, FINAL_EVAL = block <= 3, block == 4
XGB_BASE = dict(tree_method="hist", n_jobs=-1, random_state=SEED)


def mae(a, b):
    return float(np.abs(np.asarray(a) - np.asarray(b)).mean())


def xgb(params, **extra):
    return XGBRegressor(**{**params, **XGB_BASE, **extra})


def tuning_score(predict):
    """Mean MAE on V3 rows over the two tuning folds. `predict(fit_mask, eval_mask)` returns predictions."""
    scores = []
    for fit_mask, eval_mask in TUNING:
        fit, ev = fit_mask & v3, eval_mask & v3
        scores.append(mae(y[ev], predict(fit, ev)))
    return float(np.mean(scores))


# ---------------------------------------------------------------- 1. tune the base learners on Q2 and Q3 only
space = {"n_estimators": [100, 200, 300, 500, 800], "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.1], "max_depth": [2, 3, 4, 5],
         "min_child_weight": [1, 5, 10, 20, 40], "subsample": [0.7, 0.85, 1.0], "colsample_bytree": [0.6, 0.8, 1.0], "reg_lambda": [1, 5, 10, 20]}
search = []
for params in ParameterSampler(space, n_iter=N_SEARCH, random_state=SEED):
    params = {**params, "objective": "reg:absoluteerror"}
    score = tuning_score(lambda fit, ev: xgb(params).fit(X[fit], y[fit]).predict(X[ev]))
    search.append({**params, "tuning_mae": score})
search = pd.DataFrame(search).sort_values("tuning_mae")
search.round(4).to_csv(TAB / "xgboost_search.csv", index=False, lineterminator="\n")
best = search.iloc[0].drop("tuning_mae").to_dict()
for key in ["n_estimators", "max_depth", "min_child_weight", "reg_lambda"]:
    best[key] = int(best[key])
print("best XGBoost:", best, "tuning MAE", round(search.tuning_mae.iloc[0], 4), flush=True)

rf_grid = [{"min_samples_leaf": leaf, "max_features": mf} for leaf in [3, 5, 10, 20, 40] for mf in [0.2, 0.33, 0.5]]


def forest(params):
    return RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=SEED, **params)


rf_scores = [{**p, "tuning_mae": tuning_score(lambda fit, ev: forest(p).fit(X[fit], y[fit]).predict(X[ev]))} for p in rf_grid]
rf_best_row = min(rf_scores, key=lambda r: r["tuning_mae"])
rf_best = {k: rf_best_row[k] for k in ["min_samples_leaf", "max_features"]}
pd.DataFrame(rf_scores).round(4).to_csv(TAB / "random_forest_search.csv", index=False, lineterminator="\n")
print("best forest:", rf_best_row, flush=True)


# ---------------------------------------------------------------- 2. candidate models
def ridge_model():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 11)))


def predict_ridge(fit, ev):
    return ridge_model().fit(X[fit], y[fit]).predict(X[ev])


def predict_forest(fit, ev):
    return forest(rf_best).fit(X[fit], y[fit]).predict(X[ev])


def predict_xgb(fit, ev):
    return xgb(best).fit(X[fit], y[fit]).predict(X[ev])


def predict_ridge_residual(fit, ev):
    """Hybrid: Ridge for straight-line effects, XGBoost for what is left."""
    linear = ridge_model().fit(X[fit], y[fit])
    rest = y[fit] - linear.predict(X[fit])
    return linear.predict(X[ev]) + xgb(best).fit(X[fit], rest).predict(X[ev])


def cluster_pipeline(k):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), KMeans(n_clusters=k, n_init=10, random_state=SEED))


def predict_cluster_features(k):
    """Hybrid: distances to K-means centres become extra XGBoost inputs."""
    def run(fit, ev):
        km = cluster_pipeline(k).fit(frame.loc[fit, CLUSTER_FEATURES])
        extra = pd.DataFrame(km.transform(frame[CLUSTER_FEATURES]), columns=[f"dist_{i}" for i in range(k)])
        wide = pd.concat([X, extra], axis=1)
        return xgb(best).fit(wide[fit], y[fit]).predict(wide[ev])
    return run


def kmedian_cuts(values, k):
    values = np.sort(values)
    centres = np.quantile(values, (np.arange(k) + 0.5) / k)
    for _ in range(200):
        cuts = (centres[:-1] + centres[1:]) / 2
        groups = np.searchsorted(cuts, values)
        updated = np.array([np.median(values[groups == g]) if (groups == g).any() else centres[g] for g in range(k)])
        if np.allclose(updated, centres):
            break
        centres = updated
    return (centres[:-1] + centres[1:]) / 2


def predict_b_durations(k):
    """Model B as in Feng et al. (2024): cluster durations, then assign groups from predicted durations."""
    def run(fit, ev):
        cuts = kmedian_cuts(y[fit], k)
        fit_idx = np.flatnonzero(fit)
        oof = np.empty(len(fit_idx))
        for a, b in GroupKFold(n_splits=3).split(fit_idx, groups=sessions[fit_idx]):
            oof[b] = xgb(best).fit(X.iloc[fit_idx[a]], y[fit_idx[a]]).predict(X.iloc[fit_idx[b]])
        labels = np.searchsorted(cuts, oof)
        medians = np.array([np.median(y[fit_idx][labels == g]) if (labels == g).any() else np.median(y[fit]) for g in range(k)])
        return medians[np.searchsorted(cuts, xgb(best).fit(X[fit], y[fit]).predict(X[ev]))]
    return run


def predict_b_features(k):
    """Model B without any supervised model: cluster patient features, predict the group median."""
    def run(fit, ev):
        km = cluster_pipeline(k).fit(frame.loc[fit, CLUSTER_FEATURES])
        labels = km.predict(frame.loc[fit, CLUSTER_FEATURES])
        medians = np.array([np.median(y[fit][labels == g]) if (labels == g).any() else np.median(y[fit]) for g in range(k)])
        return medians[km.predict(frame.loc[ev, CLUSTER_FEATURES])]
    return run


def predict_a(fit, ev):
    return np.full(ev.sum(), np.median(y[fit]))


def predict_rule(fit, ev):
    table = data[fit].groupby(["first_visit", "any_cancer"]).serv_time_min.median()
    keys = pd.MultiIndex.from_frame(data.loc[ev, ["first_visit", "any_cancer"]])
    return table.reindex(keys).fillna(np.median(y[fit])).to_numpy()


individual = {"Ridge": predict_ridge, "Random forest": predict_forest, "XGBoost": predict_xgb,
              "Hybrid: Ridge + XGBoost residuals": predict_ridge_residual, "Hybrid: K-means distances + XGBoost": predict_cluster_features(4)}
cluster_models = {**{f"B duration clusters, K={k}": predict_b_durations(k) for k in [2, 3, 4]},
                  **{f"B feature clusters, K={k}": predict_b_features(k) for k in [2, 3, 4, 6, 8, 10, 12]}}
baselines = {"A: one median": predict_a, "Reference: first visit x cancer": predict_rule}

# Blend weights are learned on Q3 predictions only (fit on Q1-Q2).
blend_parts = ["Ridge", "Random forest", "XGBoost"]
fit_q, ev_q = (block <= 2) & v3, (block == 3) & v3
weights, _ = nnls(np.column_stack([individual[m](fit_q, ev_q) for m in blend_parts]), y[ev_q])
print("blend weights:", dict(zip(blend_parts, weights.round(3))), flush=True)


def predict_blend(fit, ev):
    return np.column_stack([individual[m](fit, ev) for m in blend_parts]) @ weights


individual["Hybrid: weighted blend"] = predict_blend

# ---------------------------------------------------------------- 3. choose on the tuning folds
tuning = pd.Series({name: tuning_score(fn) for name, fn in {**baselines, **cluster_models, **individual}.items()}, name="tuning_mae")
tuning.round(4).rename_axis("model").to_csv(TAB / "tuning_scores.csv", lineterminator="\n")
print(tuning.round(3).to_string(), flush=True)

leader = tuning[list(individual)].idxmin()
chosen_c = leader if tuning["XGBoost"] - tuning[leader] > COMPLEXITY_MARGIN else "XGBoost"
chosen_b = tuning[list(cluster_models)].idxmin()
chosen_b_independent = tuning[[m for m in cluster_models if "feature" in m]].idxmin()
print("chosen C:", chosen_c, "| chosen B:", chosen_b, "| independent B:", chosen_b_independent, flush=True)

# ---------------------------------------------------------------- 4. compare on Q4, which chose nothing
fit, ev = FINAL_FIT & v3, FINAL_EVAL & v3
rows_all = FINAL_EVAL & data.author_kept.to_numpy()
all_models = {**baselines, **cluster_models, **individual}
predictions = {name: fn(fit, rows_all) for name, fn in all_models.items()}
eval_in_rows = v3[rows_all]
y_all, s_all = y[rows_all], sessions[rows_all]


def metrics(actual, pred, session):
    error = pred - actual
    totals = pd.DataFrame({"s": session, "e": error}).groupby("s").e.sum()
    return {"visits": len(actual), "MAE": np.abs(error).mean(), "RMSE": np.sqrt((error ** 2).mean()), "bias": error.mean(),
            "R2": 1 - (error ** 2).sum() / ((actual - actual.mean()) ** 2).sum(), "within_2_min_pct": 100 * (np.abs(error) <= 2).mean(),
            "within_5_min_pct": 100 * (np.abs(error) <= 5).mean(), "session_total_MAE": np.abs(totals).mean()}


results = pd.DataFrame([{"model": n, **metrics(y_all[eval_in_rows], p[eval_in_rows], s_all[eval_in_rows])} for n, p in predictions.items()])
results = results.join(tuning, on="model").sort_values("MAE")

unique, index = np.unique(s_all[eval_in_rows], return_inverse=True)
counts = np.bincount(index)
draws = np.random.default_rng(SEED).integers(0, len(unique), (N_BOOT, len(unique)))


def per_session(pred):
    return np.bincount(index, weights=np.abs(pred[eval_in_rows] - y_all[eval_in_rows]))


def mae_interval(name):
    boot = per_session(predictions[name])[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return np.percentile(boot, [2.5, 97.5])


intervals = {name: mae_interval(name) for name in predictions}
results["mae_ci_low"] = results.model.map(lambda m: intervals[m][0])
results["mae_ci_high"] = results.model.map(lambda m: intervals[m][1])
results.round(3).to_csv(TAB / "q4_results.csv", index=False, lineterminator="\n")


def compare(better, against):
    a, b = per_session(predictions[better]), per_session(predictions[against])
    boot = (b[draws].sum(axis=1) - a[draws].sum(axis=1)) / counts[draws].sum(axis=1)
    return {"better": better, "against": against, "mae_lower_by": (b.sum() - a.sum()) / counts.sum(),
            "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5)}


pairs = [(chosen_c, "A: one median"), (chosen_c, chosen_b), (chosen_c, chosen_b_independent), (chosen_c, "Reference: first visit x cancer"),
         (chosen_b, "A: one median"), (chosen_b_independent, "A: one median"), ("Reference: first visit x cancer", "A: one median"),
         (chosen_b, chosen_b_independent), (chosen_b, "Reference: first visit x cancer"),
         *[(m, "XGBoost") for m in individual if m != "XGBoost"]]
compared = pd.DataFrame([compare(a, b) for a, b in pairs if a != b])
compared.round(3).to_csv(TAB / "q4_paired_comparisons.csv", index=False, lineterminator="\n")

# ---------------------------------------------------------------- 5. what each kind of input adds (XGBoost)
input_sets = {"Visit details only": list(visit.columns), "Visit + history": [*visit.columns, *HIST], "Visit + session size": [*visit.columns, "session_size"],
              "Visit + history + session size (main)": MAIN, "Main + queue position (not usable)": [*MAIN, "position"]}
rows = []
for name, columns in input_sets.items():
    tuned = np.mean([mae(y[e & v3], xgb(best).fit(frame.loc[f & v3, columns], y[f & v3]).predict(frame.loc[e & v3, columns])) for f, e in TUNING])
    q4 = xgb(best).fit(frame.loc[fit, columns], y[fit]).predict(frame.loc[ev, columns])
    rows.append({"inputs": name, "tuning_mae": tuned, **{k: v for k, v in metrics(y[ev], q4, sessions[ev]).items() if k in ["MAE", "R2"]}})
pd.DataFrame(rows).round(3).to_csv(TAB / "input_sets.csv", index=False, lineterminator="\n")

# ---------------------------------------------------------------- 6. which inputs does the model rely on? (Q4)
model = xgb(best).fit(X[fit], y[fit])
base_mae = mae(y[ev], model.predict(X[ev]))
groups = {"Session size": ["session_size"], "Patient history": HIST, "Visit number": ["log_visit_no", "first_visit", "episode_index"],
          "Cancer": ["main_cancer", "secondary_cancer"], "Address": [c for c in X.columns if c.startswith("addr_")], "Gender": ["male"],
          "Weekday and working day": ["working_day", *[c for c in X.columns if c.startswith("day_")]], "Morning or afternoon": ["afternoon"]}
rng = np.random.default_rng(SEED)
rows = []
for name, columns in groups.items():
    rises = []
    for _ in range(20):
        shuffled = X[ev].copy()
        order = rng.permutation(len(shuffled))
        shuffled[columns] = shuffled[columns].to_numpy()[order]
        rises.append(mae(y[ev], model.predict(shuffled)) - base_mae)
    rows.append({"input_group": name, "mae_rise": np.mean(rises), "sd": np.std(rises, ddof=1)})
pd.DataFrame(rows).sort_values("mae_rise", ascending=False).round(3).to_csv(TAB / "input_importance.csv", index=False, lineterminator="\n")

# ---------------------------------------------------------------- 7. predictions for planning: percentiles and session totals
planning = {"Median model": xgb(best).fit(X[fit], y[fit]).predict(X[ev]),
            "Mean model": xgb({**best, "objective": "reg:squarederror"}).fit(X[fit], y[fit]).predict(X[ev])}
calibration = []
for q in QUANTILES:
    pred = xgb({**best, "objective": "reg:quantileerror", "quantile_alpha": q}).fit(X[fit], y[fit]).predict(X[ev])
    planning[f"{int(q * 100)}th percentile model"] = pred
    const = np.quantile(y[fit], q)
    loss = lambda p: np.mean(np.maximum(q * (y[ev] - p), (q - 1) * (y[ev] - p)))
    calibration.append({"target_pct": int(q * 100), "share_covered_pct": 100 * (y[ev] <= pred).mean(), "mean_slot_min": pred.mean(), "one_value_for_all_min": const,
                        "share_covered_one_value_pct": 100 * (y[ev] <= const).mean(), "pinball_model": loss(pred), "pinball_one_value": loss(const)})
pd.DataFrame(calibration).round(3).to_csv(TAB / "quantile_calibration.csv", index=False, lineterminator="\n")
planning["One median for everybody"] = np.full(ev.sum(), np.median(y[fit]))
planning["One mean for everybody"] = np.full(ev.sum(), y[fit].mean())
actual = pd.Series(y[ev]).groupby(sessions[ev]).sum()
rows = []
for name, pred in planning.items():
    gap = pd.Series(pred).groupby(sessions[ev]).sum() - actual
    rows.append({"prediction": name, "bias_per_visit": (pred - y[ev]).mean(), "session_total_bias": gap.mean(), "session_total_MAE": gap.abs().mean(),
                 "share_sessions_over_booked_pct": 100 * (gap > 0).mean()})
pd.DataFrame(rows).round(3).to_csv(TAB / "session_planning.csv", index=False, lineterminator="\n")

# ---------------------------------------------------------------- 8. V2 sensitivity check
x_v2 = pd.concat([visit, history("in_v2_no_final"), data[["session_size"]]], axis=1)[MAIN]
fit_v2 = FINAL_FIT & v2
pred_v2 = xgb(best).fit(x_v2[fit_v2], y[fit_v2])
ev_v2 = FINAL_EVAL & v2
rows = [{"trained_on": "V3", "scored_on": "V3 visits", **metrics(y[ev], model.predict(X[ev]), sessions[ev])},
        {"trained_on": "V2", "scored_on": "V3 visits", **metrics(y[ev], pred_v2.predict(x_v2[ev]), sessions[ev])},
        {"trained_on": "V3", "scored_on": "V2 visits", **metrics(y[ev_v2], model.predict(X[ev_v2]), sessions[ev_v2])},
        {"trained_on": "V2", "scored_on": "V2 visits", **metrics(y[ev_v2], pred_v2.predict(x_v2[ev_v2]), sessions[ev_v2])}]
pd.DataFrame(rows).round(3).to_csv(TAB / "v2_sensitivity.csv", index=False, lineterminator="\n")

# ---------------------------------------------------------------- 9. who is predicted well? (Q4, chosen Model C against Model A)
pred_c, pred_a = predictions[chosen_c][eval_in_rows], predictions["A: one median"][eval_in_rows]
info = data[rows_all].reset_index(drop=True)[eval_in_rows]
truth = y_all[eval_in_rows]
masks = {"All": np.ones(len(info), bool), "First visit": info.first_visit.to_numpy(), "Follow-up": ~info.first_visit.to_numpy(),
         "Cancer recorded": info.any_cancer.to_numpy(), "Female": (info.gender == "F").to_numpy(), "Male": (info.gender == "M").to_numpy(),
         "Address in the city": (info.address == "In the city").to_numpy(), "Address out of city": (info.address == "Out of city").to_numpy(),
         "Address out of province": (info.address == "Out of province").to_numpy(), "Address unknown": (info.address == "Unknown").to_numpy(),
         "With earlier patient history": frame.hist_mean[rows_all].to_numpy()[eval_in_rows] > 0, "No earlier patient history": ~(frame.hist_mean[rows_all].to_numpy()[eval_in_rows] > 0),
         "Sessions of up to 15 patients": (info.session_size <= 15).to_numpy(), "Sessions of 16 to 21 patients": info.session_size.between(16, 21).to_numpy(),
         "Sessions of 22 or more": (info.session_size >= 22).to_numpy()}
pd.DataFrame([{"group": n, "visits": int(m.sum()), "mae_model_a": mae(truth[m], pred_a[m]), "mae_model_c": mae(truth[m], pred_c[m]),
               "gain": mae(truth[m], pred_a[m]) - mae(truth[m], pred_c[m]), "bias_model_c": (pred_c[m] - truth[m]).mean()} for n, m in masks.items()]) \
    .round(3).to_csv(TAB / "error_by_group.csv", index=False, lineterminator="\n")

spread = pd.Series({"sd_actual": y[ev].std(), "sd_predicted": planning["Median model"].std(), "pred_p5": np.percentile(planning["Median model"], 5),
                    "pred_p95": np.percentile(planning["Median model"], 95), "actual_p5": np.percentile(y[ev], 5), "actual_p95": np.percentile(y[ev], 95)}, name="minutes")
spread.round(2).rename_axis("measure").to_csv(TAB / "prediction_spread.csv", lineterminator="\n")

# ---------------------------------------------------------------- 10. rolling 2018 predictions for later steps, and the frozen choices
everyone = data[["record_id", "session", "position", "patient_id", "rolling_block", "in_v3_measurement_aware", "serv_time_min"]].copy()
for name in ["pred_a", "pred_b", "pred_c", "pred_mean", *[f"pred_q{int(q * 100)}" for q in QUANTILES]]:
    everyone[name] = np.nan
for b in [2, 3, 4]:
    f, e = (block < b) & v3, block == b
    everyone.loc[e, "pred_a"] = predict_a(f, e)
    everyone.loc[e, "pred_b"] = all_models[chosen_b](f, e)
    everyone.loc[e, "pred_c"] = all_models[chosen_c](f, e)
    everyone.loc[e, "pred_mean"] = xgb({**best, "objective": "reg:squarederror"}).fit(X[f], y[f]).predict(X[e])
    for q in QUANTILES:
        everyone.loc[e, f"pred_q{int(q * 100)}"] = xgb({**best, "objective": "reg:quantileerror", "quantile_alpha": q}).fit(X[f], y[f]).predict(X[e])
everyone.round(3).to_csv(HERE / "rolling_predictions_2018.csv", index=False, lineterminator="\n")

spec = {"frozen_on": "2026-11-02", "training_data": "V3, all of 2018", "sensitivity_data": "V2", "model_a": "training median",
        "model_b": chosen_b, "model_b_independent": chosen_b_independent, "model_c": chosen_c, "xgboost_settings": best, "random_forest_settings": rf_best,
        "blend_weights": dict(zip(blend_parts, weights.round(4).tolist())), "inputs": MAIN, "cluster_inputs": CLUSTER_FEATURES,
        "planning_percentiles": QUANTILES, "excluded_inputs": {"position": "decided by the schedule"}}
(HERE / "frozen_model_spec.json").write_text(json.dumps(spec, indent=2))

pd.set_option("display.width", 200, "display.max_columns", 30, "display.max_rows", 100, "display.max_colwidth", 44)
print(results.round(3).to_string(index=False))
print(compared.round(3).to_string(index=False))
for name in ["input_sets", "input_importance", "quantile_calibration", "session_planning", "v2_sensitivity", "error_by_group", "prediction_spread"]:
    print(f"\n--- {name}\n" + pd.read_csv(TAB / f"{name}.csv").to_string(index=False))
