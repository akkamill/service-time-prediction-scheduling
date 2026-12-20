"""Item 7: what drives Model C?

Refits the frozen Model C on 2018 and explains its 2019 predictions in two ways:
  * Contribution: how many minutes each input moves a prediction, on average (SHAP values from XGBoost itself).
  * Shuffle test: how much worse the error gets on 2019 V3 visits when one group of inputs is scrambled.
Reports only.
"""
from shared import *  # noqa: F403
from xgboost import DMatrix, XGBRegressor

data, X = visit_table()
y = data.serv_time_min.to_numpy()
v3 = data.in_v3_measurement_aware.to_numpy()
fit, target = (data.split == "train").to_numpy() & v3, (data.split == "test").to_numpy()
model = XGBRegressor(**XGB).fit(X[fit], y[fit])
contributions = model.get_booster().predict(DMatrix(X[target], feature_names=X.columns.tolist()), pred_contribs=True)[:, :-1]

GROUPS = {"Patient history": ["hist_visits", "hist_mean", "hist_last", "hist_sessions_since"], "Session size": ["session_size"], "Visit number and episode": ["log_visit_no", "first_visit", "episode_index"],
          "Cancer": ["main_cancer", "secondary_cancer"], "Timing": ["afternoon", "working_day", "day_Tuesday", "day_Wednesday", "day_Friday", "day_Saturday"], "Address": [c for c in X.columns if c.startswith("addr_")], "Gender": ["male"]}
assert sorted(sum(GROUPS.values(), [])) == sorted(X.columns), set(X.columns) ^ set(sum(GROUPS.values(), []))
by_input = pd.DataFrame({"input": X.columns, "mean_minutes": np.abs(contributions).mean(axis=0)}).sort_values("mean_minutes", ascending=False)
by_input.round(3).to_csv(OUT / "item7_contribution_by_input.csv", index=False, lineterminator="\n")

base_error = np.abs(model.predict(X[target & v3]) - y[target & v3]).mean()
rng = np.random.default_rng(42)
rows = []
for group, columns in GROUPS.items():
    indices = [X.columns.get_loc(c) for c in columns]
    worse = []
    for _ in range(30):
        scrambled = X[target & v3].copy()
        scrambled[columns] = scrambled[columns].to_numpy()[rng.permutation(len(scrambled))]
        worse.append(np.abs(model.predict(scrambled) - y[target & v3]).mean() - base_error)
    rows.append({"group": group, "inputs": len(columns), "mean_minutes": np.abs(contributions[:, indices].sum(axis=1)).mean(), "mae_worse_by": float(np.mean(worse))})
groups = pd.DataFrame(rows).sort_values("mean_minutes", ascending=False)
groups.round(3).to_csv(OUT / "item7_contribution_by_group.csv", index=False, lineterminator="\n")

frame = X[target].copy()
frame["history_effect"] = contributions[:, X.columns.get_loc("hist_mean")]
frame["size_effect"] = contributions[:, X.columns.get_loc("session_size")]
frame["first_effect"] = contributions[:, X.columns.get_loc("first_visit")]
points = frame.groupby(pd.cut(frame.hist_mean, [0, 8, 10, 12, 14, 16, 20, 60]), observed=True).agg(visits=("history_effect", "size"), effect=("history_effect", "mean")).reset_index()
points["hist_mean"] = points.hist_mean.astype(str)
points.round(2).to_csv(OUT / "item7_history_effect.csv", index=False, lineterminator="\n")
sizes = frame.groupby(pd.cut(frame.session_size, [0, 12, 15, 18, 21, 40]), observed=True).agg(visits=("size_effect", "size"), effect=("size_effect", "mean")).reset_index()
sizes["session_size"] = sizes.session_size.astype(str)
sizes.round(2).to_csv(OUT / "item7_size_effect.csv", index=False, lineterminator="\n")
first = frame.groupby("first_visit").first_effect.mean()
pd.DataFrame([{"first_visit": int(k), "effect": v} for k, v in first.items()]).round(2).to_csv(OUT / "item7_first_visit_effect.csv", index=False, lineterminator="\n")
pd.set_option("display.width", 160, "display.max_columns", 20)
print("MAE", round(base_error, 3))
print(groups.round(3).to_string(index=False))
print(by_input.head(10).round(3).to_string(index=False))
print(points.round(2).to_string(index=False))
print(sizes.round(2).to_string(index=False))
print(first.round(2).to_string())
