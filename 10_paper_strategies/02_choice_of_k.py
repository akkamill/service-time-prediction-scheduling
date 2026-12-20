"""Check 2: how many groups should Model B have? Elbow and silhouette, as Feng et al. (2024) used, next to the
prediction-error rule the project used in Step 3.

Data: the 2,659 V3 visits of 2018 (the Model B training data). 2019 is not used.
  * K-median and K-means on the duration alone (one number per visit), K = 1..8:
      elbow  = total within-group error (sum of absolute errors for K-median, sum of squares for K-means)
      silhouette = how much closer each visit is to its own group than to the next group (-1 to 1, higher is better)
  * Prediction error: tuning MAE of Model B built with each K, on the Step 3 tuning folds (Q1 -> Q2, Q1-Q2 -> Q3).
  * K-means on patient details (the independent Model B), K = 2..12, for the elbow and silhouette only.
"""
from common6 import *  # noqa: F403
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.metrics import silhouette_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

XGB = {**spec["xgboost_settings"], "tree_method": "hist", "n_jobs": -1, "random_state": SEED}
data, X = visit_table()
keep = ((data.split == "train") & data.in_v3_measurement_aware).to_numpy()
data, X = data[keep].reset_index(drop=True), X[keep].reset_index(drop=True)
y, block, sessions = data.serv_time_min.to_numpy(), data.rolling_block.to_numpy(), data.session.to_numpy()
print("visits:", len(y), flush=True)
KS = range(1, 9)

# ---------------------------------------------------------------- elbow and silhouette on durations
rows = []
x1 = y.reshape(-1, 1)
for k in KS:
    centres, cuts = kmedian_1d(y, k)
    lab_med = np.searchsorted(cuts, y)
    sae = np.abs(y - centres[lab_med]).sum()
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(x1)
    rows.append({"K": k, "kmedian_sum_abs_error": sae, "kmeans_sum_sq_error": km.inertia_,
                 "kmedian_silhouette": silhouette_score(x1, lab_med) if k > 1 else np.nan,
                 "kmeans_silhouette": silhouette_score(x1, km.labels_) if k > 1 else np.nan,
                 "kmedian_centres": " / ".join(f"{c:.1f}" for c in centres), "kmeans_centres": " / ".join(f"{c:.1f}" for c in np.sort(km.cluster_centers_.ravel())),
                 "kmedian_smallest_group": int(np.bincount(lab_med).min())})
elbow = pd.DataFrame(rows)
for col in ["kmedian_sum_abs_error", "kmeans_sum_sq_error"]:
    first = elbow[col].iloc[0]
    elbow[col.replace("sum", "share_explained").replace("_error", "")] = 1 - elbow[col] / first
    elbow[col + "_drop_pct"] = 100 * (-elbow[col].diff()) / first


def knee(values):
    """Elbow by the largest distance from the straight line joining the first and last points (Kneedle idea)."""
    v = np.asarray(values, float)
    xs = np.linspace(0, 1, len(v))
    vs = (v - v.min()) / (v.max() - v.min())
    line = vs[0] + (vs[-1] - vs[0]) * xs
    return int(np.argmax(np.abs(line - vs)))


elbow_k = {"K-median": list(KS)[knee(elbow.kmedian_sum_abs_error)], "K-means": list(KS)[knee(elbow.kmeans_sum_sq_error)]}
best_sil = {"K-median": int(elbow.loc[elbow.kmedian_silhouette.idxmax(), "K"]), "K-means": int(elbow.loc[elbow.kmeans_silhouette.idxmax(), "K"])}

# ---------------------------------------------------------------- prediction error of Model B by K (Step 3 tuning folds)
folds = [(block == 1, block == 2), (block <= 2, block == 3)]
fold_cache = []
for fit, ev in folds:
    idx = np.flatnonzero(fit)
    oof = np.empty(len(idx))
    for a, b in GroupKFold(n_splits=3).split(idx, groups=sessions[idx]):
        oof[b] = XGBRegressor(**XGB).fit(X.iloc[idx[a]], y[idx[a]]).predict(X.iloc[idx[b]])
    pred = XGBRegressor(**XGB).fit(X[fit], y[fit]).predict(X[ev])
    fold_cache.append((fit, ev, oof, pred))


def tuning_mae(k, method):
    scores = []
    for fit, ev, oof, pred in fold_cache:
        if method == "K-median":
            _, cuts = kmedian_1d(y[fit], k)
        else:
            c = np.sort(KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(y[fit].reshape(-1, 1)).cluster_centers_.ravel())
            cuts = (c[:-1] + c[1:]) / 2
        labels = np.searchsorted(cuts, oof)
        values = np.array([np.median(y[fit][labels == g]) if (labels == g).any() else np.median(y[fit]) for g in range(k)])
        scores.append(np.abs(values[np.searchsorted(cuts, pred)] - y[ev]).mean())
    return float(np.mean(scores))


tuning = pd.DataFrame([{"K": k, "kmedian_tuning_mae": tuning_mae(k, "K-median"), "kmeans_tuning_mae": tuning_mae(k, "K-means")} for k in KS])
elbow = elbow.merge(tuning, on="K")
elbow.round(4).to_csv(OUT / "choice_of_k_durations.csv", index=False, lineterminator="\n")

# ---------------------------------------------------------------- K-means on patient details (independent Model B)
features = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit_transform(X[spec["cluster_inputs"]])
rows = []
for k in range(2, 13):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(features)
    rows.append({"K": k, "sum_sq_error": km.inertia_, "silhouette": silhouette_score(features, km.labels_)})
feature_k = pd.DataFrame(rows)
feature_k["drop_pct"] = 100 * (-feature_k.sum_sq_error.diff()) / feature_k.sum_sq_error.iloc[0]
feature_k.round(4).to_csv(OUT / "choice_of_k_patient_features.csv", index=False, lineterminator="\n")

summary = pd.DataFrame([
    {"method": "K-median on durations", "elbow_K": elbow_k["K-median"], "best_silhouette_K": best_sil["K-median"], "lowest_tuning_error_K": int(elbow.loc[elbow.kmedian_tuning_mae.idxmin(), "K"])},
    {"method": "K-means on durations", "elbow_K": elbow_k["K-means"], "best_silhouette_K": best_sil["K-means"], "lowest_tuning_error_K": int(elbow.loc[elbow.kmeans_tuning_mae.idxmin(), "K"])},
    {"method": "K-means on patient details", "elbow_K": int(feature_k.K.iloc[knee(feature_k.sum_sq_error)]), "best_silhouette_K": int(feature_k.loc[feature_k.silhouette.idxmax(), "K"]), "lowest_tuning_error_K": 3}])
summary.to_csv(OUT / "choice_of_k_summary.csv", index=False, lineterminator="\n")

# ---------------------------------------------------------------- figure
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3de"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
panels = [("a. Elbow: error left inside the groups", ["kmedian_sum_abs_error", "kmeans_sum_sq_error"], "Share of K = 1 error left", True),
          ("b. Silhouette (higher is tidier)", ["kmedian_silhouette", "kmeans_silhouette"], "Average silhouette", False),
          ("c. Prediction error of Model B (2018 tuning)", ["kmedian_tuning_mae", "kmeans_tuning_mae"], "MAE (min)", False)]
for ax, (title, cols, ylabel, normalise) in zip(axes, panels):
    for col, colour, label in zip(cols, [BLUE, ORANGE], ["K-median", "K-means"]):
        values = elbow[col] / elbow[col].iloc[0] if normalise else elbow[col]
        ax.plot(elbow.K, values, color=colour, lw=2, marker="o", ms=5, label=label)
    ax.set_title(title, loc="left", fontsize=9.5, color=INK)
    ax.set_xlabel("Number of groups K")
    ax.set_ylabel(ylabel)
    ax.set_xticks(list(KS))
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
axes[0].legend(frameon=False, loc="upper right")
axes[2].axvline(4, color=MUTED, lw=1, ls=":")
axes[2].annotate("K = 4 (frozen Model B)", (4, elbow.kmedian_tuning_mae.max()), xytext=(4.2, elbow.kmedian_tuning_mae.max()), fontsize=8, color=MUTED, va="top")
fig.tight_layout()
fig.savefig(FIG / "fig1_choice_of_k.png", dpi=200)

pd.set_option("display.width", 250, "display.max_columns", 30)
print(elbow.round(3).to_string(index=False))
print(feature_k.round(3).to_string(index=False))
print(summary.to_string(index=False))
