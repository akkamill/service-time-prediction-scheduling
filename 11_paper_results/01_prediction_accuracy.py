"""Prediction accuracy (MAE, RMSE, R2) of both XGBoost variants, next to the other models.

Model C (absolute-error loss) and Model C (squared-error loss) share every hyperparameter; only the objective differs
(03_models/models.py, 07_final_test/final_models.py). Both were fitted once on all 2018 V3 visits and predict 2019.
Also answers: how the 95% intervals were computed (session bootstrap) and whether repeated visits of the same patient
matter (patient bootstrap as a check), and the session-total error behind '16.3 against 19.5'.
"""
from rev_common import *  # noqa: F403

N_BOOT, SEED_BOOT = 2000, 42
MODELS = {"Model A (one median)": "pred_a", "First visit": "pred_fv", "First visit × cancer": "pred_rule", "Model B (K=3)": "pred_b3",
          "Model B (K=4)": "pred_b", "Model C (absolute-error loss)": "pred_c", "Model C (squared-error loss)": "pred_mean"}


def metrics(actual, pred, session):
    e = pred - actual
    totals = pd.DataFrame({"s": session, "e": e}).groupby("s").e.sum()
    return {"visits": len(actual), "MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean()), "R2": 1 - (e ** 2).sum() / ((actual - actual.mean()) ** 2).sum(),
            "bias": e.mean(), "session_total_MAE": totals.abs().mean(), "session_total_bias": totals.mean()}


def cluster_ci(abs_err, cluster, seed=SEED_BOOT):
    """Percentile interval of MAE when whole clusters (sessions or patients) are resampled."""
    uniq, idx = np.unique(cluster, return_inverse=True)
    sums, counts = np.bincount(idx, weights=abs_err), np.bincount(idx)
    draws = np.random.default_rng(seed).integers(0, len(uniq), (N_BOOT, len(uniq)))
    boot = sums[draws].sum(1) / counts[draws].sum(1)
    return np.percentile(boot, [2.5, 97.5])


def diff_ci(err_a, err_b, cluster, seed=SEED_BOOT):
    """MAE(a) - MAE(b), clustered bootstrap."""
    uniq, idx = np.unique(cluster, return_inverse=True)
    sa, sb, counts = np.bincount(idx, weights=err_a), np.bincount(idx, weights=err_b), np.bincount(idx)
    draws = np.random.default_rng(seed).integers(0, len(uniq), (N_BOOT, len(uniq)))
    boot = (sa[draws].sum(1) - sb[draws].sum(1)) / counts[draws].sum(1)
    return err_a.mean() - err_b.mean(), *np.percentile(boot, [2.5, 97.5])


def table(frame, period):
    y = frame.serv_time_min.to_numpy(float)
    rows = []
    for name, col in MODELS.items():
        p = frame[col].to_numpy(float)
        row = {"period": period, "model": name, **metrics(y, p, frame.session.to_numpy())}
        row["mae_ci_session_low"], row["mae_ci_session_high"] = cluster_ci(np.abs(p - y), frame.session.to_numpy())
        row["mae_ci_patient_low"], row["mae_ci_patient_high"] = cluster_ci(np.abs(p - y), frame.patient_id.to_numpy())
        rows.append(row)
    return pd.DataFrame(rows)


facts = pd.read_csv(ROOT / "data/processed/consultations.csv", keep_default_na=False, na_values=[""])[["record_id", "patient_id"]]
t19 = test[test.in_v3_measurement_aware].merge(facts, on="record_id", how="left")
assert len(t19) == 2850 and t19.patient_id.notna().all()
roll = pd.read_csv(PW / "rolling_predictions_2018_extended.csv")
q4 = roll[(roll.rolling_block == 4) & roll.in_v3_measurement_aware & roll.pred_mean.notna()]

acc = pd.concat([table(t19, "2019 test"), table(q4, "2018 Q4 (fitted on Q1-Q3)")])
acc.round(4).to_csv(OUT / "accuracy_both_xgboost_variants.csv", index=False, lineterminator="\n")

# reproduction check against the paper's Table 7
c = acc[(acc.period == "2019 test") & (acc.model == "Model C (absolute-error loss)")].iloc[0]
assert abs(c.MAE - 3.790) < 0.001 and abs(c.RMSE - 5.193) < 0.001 and abs(c.R2 - 0.175) < 0.001, c

# paired comparisons on 2019 with session and patient clusters
y = t19.serv_time_min.to_numpy(float)
err = {n: np.abs(t19[c].to_numpy(float) - y) for n, c in MODELS.items()}
pairs = [("Model C (absolute-error loss)", "Model A (one median)"), ("Model C (squared-error loss)", "Model A (one median)"),
         ("Model C (squared-error loss)", "Model C (absolute-error loss)"), ("Model C (absolute-error loss)", "Model B (K=4)"),
         ("Model C (absolute-error loss)", "First visit × cancer"), ("First visit × cancer", "Model A (one median)"),
         ("Model B (K=3)", "Model B (K=4)"), ("Model B (K=4)", "Model A (one median)")]
rows = []
for a, b in pairs:
    for clus in ["session", "patient_id"]:
        d, lo, hi = diff_ci(err[a], err[b], t19[clus].to_numpy())
        rows.append({"model": a, "against": b, "resampled_unit": "session" if clus == "session" else "patient", "mae_difference": d, "ci_low": lo, "ci_high": hi})
paired = pd.DataFrame(rows)
paired.round(4).to_csv(OUT / "accuracy_paired_differences.csv", index=False, lineterminator="\n")

pd.set_option("display.width", 250, "display.max_columns", 30)
print(acc.round(3).to_string(index=False))
print(paired.round(3).to_string(index=False))
print("patients in 2019 V3:", t19.patient_id.nunique(), "visits:", len(t19), "sessions:", t19.session.nunique())
