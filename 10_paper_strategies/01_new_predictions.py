"""Check 1: predictions for the extra grouping models, and their accuracy (RQ1).

New models (all built with the frozen Step 3 recipe; nothing frozen changes):
  * Model B, K = 3: three duration clusters, patients placed by the XGBoost prediction, as Model B with K = 4.
  * First visit only: median of 2018 V3 durations for first visits and for follow-ups. No ML.
  * First visit x cancer: the median of each of the four groups. No ML. (Already in Step 6 as a reference.)
Model B with K = 4 is rebuilt the same way as a reproduction check against 07_final_test/results/predictions.csv.

Predictions are made twice, exactly as for the frozen models:
  * rolling 2018 (blocks 2-4, each fitted on earlier blocks): used to choose slot scales on Q4 and as RQ2 pools;
  * 2019 (fitted on all 2018 V3 visits): the exploratory test.
"""
from common6 import *  # noqa: F403

XGB = {**spec["xgboost_settings"], "tree_method": "hist", "n_jobs": -1, "random_state": SEED}
data, X = visit_table()
y = data.serv_time_min.to_numpy()
v3 = data.in_v3_measurement_aware.to_numpy()
sessions = data.session.to_numpy()
block = data.rolling_block.to_numpy()
train = (data.split == "train").to_numpy()
test = (data.split == "test").to_numpy()


def cluster_model(fit, target, k):
    """Model B with k duration clusters: cuts from fit durations, group values from out-of-fold placement."""
    _, cuts = kmedian_1d(y[fit], k)
    idx = np.flatnonzero(fit)
    oof = np.empty(len(idx))
    for a, b in GroupKFold(n_splits=3).split(idx, groups=sessions[idx]):
        oof[b] = XGBRegressor(**XGB).fit(X.iloc[idx[a]], y[idx[a]]).predict(X.iloc[idx[b]])
    labels = np.searchsorted(cuts, oof)
    values = np.array([np.median(y[idx][labels == g]) if (labels == g).any() else np.median(y[fit]) for g in range(k)])
    pred_c = XGBRegressor(**XGB).fit(X[fit], y[fit]).predict(X[target])
    info = pd.DataFrame({"group": np.arange(1, k + 1), "placed_visits": np.bincount(labels, minlength=k), "group_value_min": values,
                         "cut_above_min": np.append(cuts, np.nan)})
    centres, _ = kmedian_1d(y[fit], k)
    real = np.searchsorted(cuts, y[fit])
    info["kmedian_centre_min"] = centres
    info["visits_by_real_duration"] = np.bincount(real, minlength=k)
    group = np.searchsorted(cuts, pred_c)
    return values[group], info, group + 1


def rule(fit, target, keys):
    table = data[fit].groupby(keys).serv_time_min.median()
    index = pd.MultiIndex.from_frame(data.loc[target, keys]) if len(keys) > 1 else data.loc[target, keys[0]]
    return table.reindex(index).fillna(np.median(y[fit])).to_numpy(), table


def all_new(fit, target):
    b3, info3, g3 = cluster_model(fit, target, 3)
    b4, info4, g4 = cluster_model(fit, target, 4)
    fv, fv_table = rule(fit, target, ["first_visit"])
    fc, fc_table = rule(fit, target, ["first_visit", "any_cancer"])
    return {"pred_b3": b3, "grp_b3": g3, "pred_b4_check": b4, "grp_b4": g4, "pred_fv": fv, "pred_rule_check": fc}, info3, info4, fv_table, fc_table


# ---------------------------------------------------------------- rolling 2018 predictions (blocks 2-4)
# grp_b3 / grp_b4 hold each patient's group number (1 = shortest cluster). Ranking groups by their value can mislabel them:
# with K=3 fitted on Q1 only, the top group's value (12.37, 23 patients) comes out below the middle group's (12.60).
rolling = pd.read_csv(ROOT / "03_models/rolling_predictions_2018.csv")
for col in ["pred_b3", "grp_b3", "pred_b4_check", "grp_b4", "pred_fv", "pred_rule"]:
    rolling[col] = np.nan
order = data[train].record_id.to_numpy()
assert (rolling.record_id.to_numpy() == order).all()
for b in [2, 3, 4]:
    fit, target = train & (block < b) & v3, train & (block == b)
    new, *_ = all_new(fit, target)
    rows = rolling.rolling_block == b
    for col in ["pred_b3", "grp_b3", "pred_b4_check", "grp_b4", "pred_fv"]:
        rolling.loc[rows, col] = new[col]
    rolling.loc[rows, "pred_rule"] = new["pred_rule_check"]
gap = (rolling.pred_b4_check - rolling.pred_b).abs().max()
print(f"reproduction check, rolling Model B K=4: largest difference {gap:.4f} min", flush=True)
rolling.round(3).to_csv(OUT / "rolling_predictions_2018_extended.csv", index=False, lineterminator="\n")

# ---------------------------------------------------------------- 2019 predictions (fitted on all of 2018)
fit = train & v3
new, info3, info4, fv_table, fc_table = all_new(fit, test)
frozen = pd.read_csv(ROOT / "07_final_test/results/predictions.csv")
assert (frozen.record_id.to_numpy() == data[test].record_id.to_numpy()).all()
print(f"reproduction check, 2019 Model B K=4: largest difference {np.abs(new['pred_b4_check'] - frozen.pred_b).max():.4f} min", flush=True)
print(f"reproduction check, 2019 first visit x cancer: largest difference {np.abs(new['pred_rule_check'] - frozen.pred_rule).max():.4f} min", flush=True)
extended = frozen.assign(pred_b3=new["pred_b3"], grp_b3=new["grp_b3"], grp_b4=new["grp_b4"], pred_fv=new["pred_fv"])
extended.round(3).to_csv(OUT / "predictions_2019_extended.csv", index=False, lineterminator="\n")

info3.assign(model="Model B, K=3").to_csv(OUT / "model_b3_groups.csv", index=False, lineterminator="\n")
info4.assign(model="Model B, K=4").to_csv(OUT / "model_b4_groups.csv", index=False, lineterminator="\n")
groups = pd.concat([info3.assign(model="Model B, K=3"), info4.assign(model="Model B, K=4")])
groups["placed_2019_visits"] = np.concatenate([[(np.isclose(extended.pred_b3, v)).sum() for v in info3.group_value_min],
                                               [(np.isclose(extended.pred_b, v, atol=2e-3)).sum() for v in info4.group_value_min]])
groups.round(3).to_csv(OUT / "model_b_groups.csv", index=False, lineterminator="\n")
simple = pd.concat([fv_table.rename("median_min").reset_index().assign(model="First visit only"),
                    fc_table.rename("median_min").reset_index().assign(model="First visit x cancer")])
counts_fv = data[fit].groupby("first_visit").size().rename("visits_2018")
counts_fc = data[fit].groupby(["first_visit", "any_cancer"]).size().rename("visits_2018")
simple["visits_2018"] = np.concatenate([counts_fv.to_numpy(), counts_fc.to_numpy()])
simple.round(3).to_csv(OUT / "simple_group_values.csv", index=False, lineterminator="\n")

# ---------------------------------------------------------------- RQ1 accuracy on 2019 V3 visits
scored = extended[extended.in_v3_measurement_aware].reset_index(drop=True)
actual = scored.serv_time_min.to_numpy()
NAMES = {"pred_a": "Model A: one median", "pred_fv": "First visit only (2 groups)", "pred_rule": "First visit x cancer (4 groups)",
         "pred_b_independent": "Patient-feature clusters (K-means, K=3)", "pred_b3": "Model B: duration clusters, K=3",
         "pred_b": "Model B: duration clusters, K=4", "pred_c": "Model C: XGBoost"}
uniq, inv = np.unique(scored.session.to_numpy(), return_inverse=True)
counts = np.bincount(inv)
draws = np.random.default_rng(SEED).integers(0, len(uniq), (2000, len(uniq)))


def per_session(col):
    return np.bincount(inv, weights=np.abs(scored[col].to_numpy() - actual))


rows = []
for col, name in NAMES.items():
    e = scored[col].to_numpy() - actual
    boot = per_session(col)[draws].sum(axis=1) / counts[draws].sum(axis=1)
    rows.append({"model": name, "uses_ml": col in ["pred_b3", "pred_b", "pred_c"], "MAE": np.abs(e).mean(), "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5),
                 "RMSE": np.sqrt((e ** 2).mean()), "bias": e.mean(), "R2": 1 - (e ** 2).sum() / ((actual - actual.mean()) ** 2).sum(), "within_5_min_pct": 100 * (np.abs(e) <= 5).mean()})
accuracy = pd.DataFrame(rows)
accuracy.round(3).to_csv(OUT / "rq1_accuracy_2019.csv", index=False, lineterminator="\n")


def paired(better, against):
    a, b = per_session(better), per_session(against)
    boot = (b[draws].sum(axis=1) - a[draws].sum(axis=1)) / counts[draws].sum(axis=1)
    return {"better": NAMES[better], "against": NAMES[against], "mae_lower_by": (b.sum() - a.sum()) / counts.sum(), "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5)}


pairs = [("pred_fv", "pred_a"), ("pred_rule", "pred_a"), ("pred_rule", "pred_fv"), ("pred_b3", "pred_a"), ("pred_b3", "pred_rule"), ("pred_b", "pred_b3"),
         ("pred_c", "pred_rule"), ("pred_c", "pred_b3"), ("pred_rule", "pred_b_independent")]
comparisons = pd.DataFrame([paired(a, b) for a, b in pairs])
comparisons.round(3).to_csv(OUT / "rq1_paired_2019.csv", index=False, lineterminator="\n")

pd.set_option("display.width", 220, "display.max_columns", 20)
print(groups.round(2).to_string(index=False))
print(simple.round(2).to_string(index=False))
print(accuracy.round(3).to_string(index=False))
print(comparisons.round(3).to_string(index=False))
