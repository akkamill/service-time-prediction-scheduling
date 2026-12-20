"""Step 7a: the final test of Models A, B and C, using only the frozen choices.

Usage: python final_models.py --dry-run   fits on Q1-Q3 2018, targets Q4 2018, writes to dry_run/. No 2019 duration is used.
       python final_models.py             fits on all of 2018, targets 2019, writes to results/. Run once.

Nothing here chooses anything. All settings come from 03_models/frozen_model_spec.json. A patient's history uses
V3 records from earlier sessions, including earlier 2019 sessions, because the clinic would know those by then.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

HERE = Path(__file__).resolve().parent
DRY = "--dry-run" in sys.argv
OUT = HERE / ("dry_run" if DRY else "results")
OUT.mkdir(exist_ok=True)
SEED, N_BOOT = 42, 2000
spec = json.loads((HERE.parent / "03_models/frozen_model_spec.json").read_text())
assert spec["model_c"] == "XGBoost" and spec["model_b"] == "B duration clusters, K=4" and spec["model_b_independent"] == "B feature clusters, K=3"
XGB = {**spec["xgboost_settings"], "tree_method": "hist", "n_jobs": -1, "random_state": SEED}
QUANTILES = spec["planning_percentiles"]

data = pd.read_csv(HERE.parent / "data/processed/consultations.csv", keep_default_na=False, na_values=[""])
data = data.sort_values(["session", "position"]).reset_index(drop=True)
if DRY:
    data = data[data.split == "train"].reset_index(drop=True)      # no 2019 row exists in a dry run
    is_fit, is_target = data.rolling_block <= 3, data.rolling_block == 4
else:
    is_fit, is_target = data.split == "train", data.split == "test"
is_fit, is_target = is_fit.to_numpy(), is_target.to_numpy()
y = data.serv_time_min.to_numpy()
v3, v2 = data.in_v3_measurement_aware.to_numpy(), data.in_v2_no_final.to_numpy()
sessions = data.session.to_numpy()

visit = pd.DataFrame({
    "log_visit_no": np.log1p(data.visit_no.astype(float)), "first_visit": data.first_visit.astype(int),
    "episode_index": data.episode_index, "male": (data.gender == "M").astype(int), "main_cancer": data.main_cancer.astype(int),
    "secondary_cancer": data.secondary_cancer.astype(int), "afternoon": (data.am_pm == "afternoon").astype(int),
    "working_day": data.working_day.astype(int),
    **{f"addr_{a.replace(' ', '_')}": (data.address == a).astype(int) for a in ["In the city", "Out of city", "Out of province", "Unknown"]},
    **{f"day_{d}": (data.day_of_week == d).astype(int) for d in ["Tuesday", "Wednesday", "Friday", "Saturday"]}})


def inputs(version_col):
    target = data.serv_time_min.where(data[version_col])
    grouped = target.groupby(data.patient_id)
    history = pd.DataFrame({
        "hist_visits": data.groupby("patient_id").cumcount(),
        "hist_mean": grouped.transform(lambda s: s.shift().expanding().mean()),
        "hist_last": grouped.transform(lambda s: s.shift().ffill()),
        "hist_sessions_since": data.session - data.groupby("patient_id").session.shift()})
    return pd.concat([visit, history, data[["session_size"]]], axis=1)


frame = inputs("in_v3_measurement_aware")
X = frame[spec["inputs"]]
assert X.columns.tolist() == spec["inputs"]
fit = is_fit & v3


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


model_c = XGBRegressor(**XGB).fit(X[fit], y[fit])
everyone = is_target
predictions = {}
predictions["pred_a"] = np.full(everyone.sum(), np.median(y[fit]))
predictions["pred_c"] = model_c.predict(X[everyone])

cuts = kmedian_cuts(y[fit], 4)
fit_idx = np.flatnonzero(fit)
oof = np.empty(len(fit_idx))
for a, b in GroupKFold(n_splits=3).split(fit_idx, groups=sessions[fit_idx]):
    oof[b] = XGBRegressor(**XGB).fit(X.iloc[fit_idx[a]], y[fit_idx[a]]).predict(X.iloc[fit_idx[b]])
labels = np.searchsorted(cuts, oof)
medians = np.array([np.median(y[fit_idx][labels == g]) if (labels == g).any() else np.median(y[fit]) for g in range(4)])
predictions["pred_b"] = medians[np.searchsorted(cuts, predictions["pred_c"])]

clusters = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), KMeans(n_clusters=3, n_init=10, random_state=SEED)).fit(frame.loc[fit, spec["cluster_inputs"]])
fit_labels = clusters.predict(frame.loc[fit, spec["cluster_inputs"]])
group_medians = np.array([np.median(y[fit][fit_labels == g]) for g in range(3)])
predictions["pred_b_independent"] = group_medians[clusters.predict(frame.loc[everyone, spec["cluster_inputs"]])]

rule = data[fit].groupby(["first_visit", "any_cancer"]).serv_time_min.median()
keys = pd.MultiIndex.from_frame(data.loc[everyone, ["first_visit", "any_cancer"]])
predictions["pred_rule"] = rule.reindex(keys).fillna(np.median(y[fit])).to_numpy()
predictions["pred_mean"] = XGBRegressor(**{**XGB, "objective": "reg:squarederror"}).fit(X[fit], y[fit]).predict(X[everyone])
for q in QUANTILES:
    predictions[f"pred_q{int(q * 100)}"] = XGBRegressor(**{**XGB, "objective": "reg:quantileerror", "quantile_alpha": q}).fit(X[fit], y[fit]).predict(X[everyone])

table = data.loc[everyone, ["record_id", "session", "position", "in_v3_measurement_aware", "in_v2_no_final", "serv_time_min"]].reset_index(drop=True)
table = pd.concat([table, pd.DataFrame(predictions)], axis=1)
table.round(3).to_csv(OUT / "predictions.csv", index=False, lineterminator="\n")

# ---------------------------------------------------------------- accuracy on V3 visits, in time order
scored = table[table.in_v3_measurement_aware].reset_index(drop=True)
actual, session_ids = scored.serv_time_min.to_numpy(), scored.session.to_numpy()
NAMES = {"pred_a": "Model A: one median", "pred_rule": "First visit x cancer rule", "pred_b_independent": "Patient-feature clusters, K=3",
         "pred_b": "Model B: duration clusters, K=4", "pred_c": "Model C: XGBoost"}


def metrics(truth, pred, session):
    error = pred - truth
    totals = pd.Series(error).groupby(session).sum()
    return {"visits": len(truth), "MAE": np.abs(error).mean(), "RMSE": np.sqrt((error ** 2).mean()), "bias": error.mean(),
            "R2": 1 - (error ** 2).sum() / ((truth - truth.mean()) ** 2).sum(), "within_5_min_pct": 100 * (np.abs(error) <= 5).mean(), "session_total_MAE": totals.abs().mean()}


unique, index = np.unique(session_ids, return_inverse=True)
counts = np.bincount(index)
draws = np.random.default_rng(SEED).integers(0, len(unique), (N_BOOT, len(unique)))
per = {c: np.bincount(index, weights=np.abs(scored[c].to_numpy() - actual)) for c in NAMES}
rows = []
for c, name in NAMES.items():
    boot = per[c][draws].sum(axis=1) / counts[draws].sum(axis=1)
    rows.append({"model": name, **metrics(actual, scored[c].to_numpy(), session_ids), "mae_ci_low": np.percentile(boot, 2.5), "mae_ci_high": np.percentile(boot, 97.5)})
pd.DataFrame(rows).sort_values("MAE").round(3).to_csv(OUT / "model_accuracy.csv", index=False, lineterminator="\n")

rows = []
for better, against in [("pred_c", "pred_a"), ("pred_c", "pred_b"), ("pred_c", "pred_b_independent"), ("pred_c", "pred_rule"), ("pred_b", "pred_a"),
                        ("pred_b_independent", "pred_a"), ("pred_b", "pred_b_independent")]:
    boot = (per[against][draws].sum(axis=1) - per[better][draws].sum(axis=1)) / counts[draws].sum(axis=1)
    rows.append({"better": NAMES[better], "against": NAMES[against], "mae_lower_by": (per[against].sum() - per[better].sum()) / counts.sum(),
                 "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5)})
pd.DataFrame(rows).round(3).to_csv(OUT / "model_paired.csv", index=False, lineterminator="\n")

rows = []
for q in QUANTILES:
    pred = scored[f"pred_q{int(q * 100)}"].to_numpy()
    const = np.quantile(y[fit], q)
    loss = lambda p: np.mean(np.maximum(q * (actual - p), (q - 1) * (actual - p)))
    rows.append({"target_pct": int(q * 100), "share_covered_pct": 100 * (actual <= pred).mean(), "mean_slot_min": pred.mean(), "pinball_model": loss(pred), "pinball_one_value": loss(const)})
pd.DataFrame(rows).round(3).to_csv(OUT / "quantile_calibration.csv", index=False, lineterminator="\n")

totals = pd.Series(actual).groupby(session_ids).sum()
rows = []
for name, col in [("Mean model", "pred_mean"), ("60th percentile model", "pred_q60"), ("Median model", "pred_c"), ("One median for everybody", "pred_a")]:
    gap = pd.Series(scored[col].to_numpy()).groupby(session_ids).sum() - totals
    rows.append({"prediction": name, "bias_per_visit": (scored[col].to_numpy() - actual).mean(), "session_total_bias": gap.mean(), "session_total_MAE": gap.abs().mean()})
pd.DataFrame(rows).round(3).to_csv(OUT / "session_planning.csv", index=False, lineterminator="\n")

# ---------------------------------------------------------------- sensitivity: train on V2
x2 = inputs("in_v2_no_final")[spec["inputs"]]
fit2 = is_fit & v2
pred_v2 = pd.Series(XGBRegressor(**XGB).fit(x2[fit2], y[fit2]).predict(x2[everyone])).to_numpy()
mask = table.in_v3_measurement_aware.to_numpy()
pd.DataFrame([{"trained_on": "V3", **metrics(actual, scored.pred_c.to_numpy(), session_ids)}, {"trained_on": "V2", **metrics(actual, pred_v2[mask], session_ids)}]) \
    .round(3).to_csv(OUT / "v2_sensitivity.csv", index=False, lineterminator="\n")

# ---------------------------------------------------------------- did accuracy hold through the test period?
period = data.loc[everyone & v3, "study_quarter"].to_numpy()
rows = [{"study_quarter": int(q), "visits": int((period == q).sum()), "mae_model_a": np.abs(scored.pred_a.to_numpy() - actual)[period == q].mean(), "mae_model_c": np.abs(scored.pred_c.to_numpy() - actual)[period == q].mean()} for q in np.unique(period)]
pd.DataFrame(rows).round(3).to_csv(OUT / "accuracy_by_quarter.csv", index=False, lineterminator="\n")

pd.set_option("display.width", 200, "display.max_columns", 30)
for name in ["model_accuracy", "model_paired", "quantile_calibration", "session_planning", "v2_sensitivity", "accuracy_by_quarter"]:
    print(f"\n--- {name}\n" + pd.read_csv(OUT / f"{name}.csv").to_string(index=False))
