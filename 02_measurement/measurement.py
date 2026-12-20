"""Step 2a: how ServTime is measured, and how much each kind of record differs. 2018 sessions only.

No 2019 duration is read into any calculation here: the script keeps train rows immediately after loading.
Output: tables/*.csv, the numbers quoted in README.md.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

HERE = Path(__file__).resolve().parent
TAB = HERE / "tables"
SEED = 42
N_BOOT = 2000

all_rows = pd.read_csv(HERE.parent / "data/processed/consultations.csv", keep_default_na=False, na_values=[""])
# Row counts for the simulation duration rule. These use labels from Step 1 only, not durations.
duration_rule = pd.DataFrame([
    {"record_type": "V3 visits", "rows": int(all_rows.in_v3_measurement_aware.sum()), "main_rule": "use the recorded duration",
     "sensitivity": "same"},
    {"record_type": "Final patient of a session", "rows": int(all_rows.is_true_last.sum()),
     "main_rule": "draw from V3 visits with the same first-visit and cancer status; add no payment time",
     "sensitivity": "recorded duration where one exists, floor 3 min"},
    {"record_type": "Non-final, ended at payment", "rows": int((all_rows.end_class == "payment_nonfinal").sum()),
     "main_rule": "draw as above", "sensitivity": "recorded duration"},
    {"record_type": "Non-final, payment time missing", "rows": int((all_rows.end_class == "next_start_no_pay").sum()),
     "main_rule": "draw as above", "sensitivity": "recorded duration"},
    {"record_type": "Other non-final visits: under 3 min, right after one, or over 60 min", "rows": int((
        ~all_rows.in_v3_measurement_aware & ~all_rows.is_true_last & (all_rows.end_class == "next_start")).sum()),
     "main_rule": "draw as above", "sensitivity": "recorded duration if at least 3 min, otherwise draw"}])
assert duration_rule.rows.sum() == len(all_rows)
duration_rule.to_csv(TAB / "simulation_duration_rule.csv", index=False, lineterminator="\n")

y = all_rows[all_rows.split == "train"].copy()
del all_rows
assert y.calendar_year.eq(2018).all()
kept = y[y.author_kept].copy()
kept["log_min"] = np.log(kept.serv_time_min)
for flag, label in [("is_final", "payment_final"), ("is_pay_mid", "payment_nonfinal"), ("is_no_pay", "next_start_no_pay")]:
    kept[flag] = (kept.end_class == label).astype(int)
for col in ["first_visit", "any_cancer", "is_true_last"]:
    kept[col] = kept[col].astype(int)
kept["afternoon"] = (kept.am_pm == "afternoon").astype(int)


def save(frame, name, **kwargs):
    frame.to_csv(TAB / name, lineterminator="\n", **kwargs)


def describe(s):
    return {"rows": len(s), "mean": s.mean(), "median": s.median(), "sd": s.std(), "p10": s.quantile(.1), "p25": s.quantile(.25),
            "p75": s.quantile(.75), "p90": s.quantile(.9), "p95": s.quantile(.95), "over_30_min_pct": 100 * (s > 30).mean()}


# ---------------------------------------------------------------- 1. duration by position from the end of the session
from_end = (kept.session_size - kept.position).clip(upper=4)
names = {0: "Final", 1: "Second to last", 2: "Third to last", 3: "Fourth to last", 4: "Earlier"}
pos = pd.DataFrame([{"position": names[k], **describe(g.serv_time_min)} for k, g in kept.groupby(from_end)])
save(pos.round(2), "position_from_end.csv", index=False)

# ---------------------------------------------------------------- 2. duration by how the record ended
ends = pd.DataFrame([{"end_class": k, **describe(g.serv_time_min)} for k, g in kept.groupby("end_class")])
save(ends.sort_values("rows", ascending=False).round(2), "duration_by_end_class.csv", index=False)

# ---------------------------------------------------------------- 3. differences adjusted for visit type, cancer, session size
fit = smf.ols("serv_time_min ~ is_final + is_pay_mid + is_no_pay + first_visit + any_cancer + session_size + afternoon", data=kept).fit(
    cov_type="cluster", cov_kwds={"groups": kept.session})
ci = fit.conf_int()
adjusted = pd.DataFrame({"minutes": fit.params, "ci_low": ci[0], "ci_high": ci[1]}).drop("Intercept").rename(index={
    "is_final": "Final, ended at payment", "is_pay_mid": "Non-final, ended at payment", "is_no_pay": "Payment time missing",
    "first_visit": "First visit", "any_cancer": "Cancer recorded", "session_size": "Each extra patient in the session",
    "afternoon": "Afternoon session"})
save(adjusted.round(2).rename_axis("term"), "adjusted_differences.csv")

# ---------------------------------------------------------------- 4. same patient, final against next_start records
final = kept[kept.is_final == 1].groupby("patient_id").serv_time_min.mean()
ordinary = kept[kept.end_class == "next_start"].groupby("patient_id").serv_time_min.mean()
paired = (final - ordinary).dropna()
rng = np.random.default_rng(SEED)
draws = rng.integers(0, len(paired), (N_BOOT, len(paired)))
boot = paired.to_numpy()[draws].mean(axis=1)
pd.Series({"patients_with_both": len(paired), "mean_extra_min": round(paired.mean(), 2), "ci_low": round(np.percentile(boot, 2.5), 2),
           "ci_high": round(np.percentile(boot, 97.5), 2), "median_extra_min": round(paired.median(), 2)}, name="value") \
    .rename_axis("measure").to_csv(TAB / "same_patient_final_extra.csv", lineterminator="\n")

# ---------------------------------------------------------------- 5. morning against afternoon (front desk lunch break)
rows = []
for period, g in kept.groupby("am_pm"):
    base = g[g.end_class == "next_start"].serv_time_min
    last = g[g.is_final == 1].serv_time_min
    all_last = y[(y.am_pm == period) & y.is_true_last]
    rows.append({"period": period, "last_patients": len(all_last), "last_over_60_min": int((all_last.filter_reason == "over_60_min").sum()),
                 "final_rows_kept": len(last), "final_mean": last.mean(), "final_median": last.median(),
                 "next_start_mean": base.mean(), "next_start_median": base.median(), "extra_mean": last.mean() - base.mean(),
                 "extra_se": (last.var() / len(last) + base.var() / len(base)) ** 0.5})
period_table = pd.DataFrame(rows)
gap = period_table.extra_mean.iloc[1] - period_table.extra_mean.iloc[0]   # morning minus afternoon
gap_se = (period_table.extra_se ** 2).sum() ** 0.5
period_table["morning_minus_afternoon"] = gap
period_table["difference_ci_low"], period_table["difference_ci_high"] = gap - 1.96 * gap_se, gap + 1.96 * gap_se
save(period_table.round(2), "morning_afternoon_final.csv", index=False)

# ---------------------------------------------------------------- 6. payment delay after the consultation
ns = kept[kept.end_class == "next_start"]
lag = ((ns.pay_s - ns.next_start_s) / 60).rename("lag")
save(pd.DataFrame([{"group": name, **describe(s)} for name, s in
                   [("all", lag), ("morning", lag[ns.am_pm == "morning"]), ("afternoon", lag[ns.am_pm == "afternoon"])]]).round(2),
     "payment_delay.csv", index=False)

# ---------------------------------------------------------------- 7. does "consultation + payment delay" reproduce final records?
rng = np.random.default_rng(SEED)
consult = ns[~ns.prev_visit_short].serv_time_min.to_numpy()
delay = lag.to_numpy()
total = rng.choice(consult, 400_000) + rng.choice(delay, 400_000)
total = total[(total >= 3) & (total <= 60)]                 # the same filter the final records passed
observed = kept[kept.is_final == 1].serv_time_min
quant = [.1, .25, .5, .75, .9]
mix = pd.DataFrame({"quantile": quant, "final_records": observed.quantile(quant).to_numpy(), "consult_plus_delay": np.quantile(total, quant),
                    "consult_only": np.quantile(consult, quant)})
save(mix.round(2), "final_as_consult_plus_delay.csv", index=False)

# ---------------------------------------------------------------- 8. why are rows without a payment time longer?
# With no PayTime, ServTime has no payment cap: it is just the gap to the next start. Compare with that same gap on rows that have PayTime.
nonfinal = kept[kept.is_true_last == 0]
has_pay, no_pay = nonfinal[nonfinal.pay_s.notna()], nonfinal[nonfinal.pay_s.isna()]
has_pay_gap = has_pay.gap_to_next_s / 60
compare = pd.DataFrame([
    {"group": "Payment time missing: recorded duration", **describe(no_pay.serv_time_min)},
    {"group": "Payment time present: recorded duration", **describe(has_pay.serv_time_min)},
    {"group": "Payment time present: gap to next start, uncapped", **describe(has_pay_gap[has_pay_gap <= 60])}])
save(compare.round(2), "missing_payment_mechanism.csv", index=False)

# ---------------------------------------------------------------- 9. the three data versions
versions = {"V1 original": "in_v1_original", "V2 final excluded": "in_v2_no_final", "V3 measurement-aware": "in_v3_measurement_aware"}
rows = []
for name, col in versions.items():
    d = y[y[col]].copy()
    d["log_min"] = np.log(d.serv_time_min)
    d["fv"], d["ac"] = d.first_visit.astype(int), d.any_cancer.astype(int)
    f = smf.ols("serv_time_min ~ fv", data=d).fit(cov_type="cluster", cov_kwds={"groups": d.patient_id})
    s = smf.ols("log_min ~ session_size + fv + ac", data=d).fit(cov_type="cluster", cov_kwds={"groups": d.session})
    sigma, _, scale = stats.lognorm.fit(d.serv_time_min, floc=0)
    rows.append({"version": name, **describe(d.serv_time_min),
                 "first_visit_extra_min": f.params["fv"], "first_ci_low": f.conf_int().loc["fv", 0], "first_ci_high": f.conf_int().loc["fv", 1],
                 "pct_per_extra_patient": 100 * (np.exp(s.params["session_size"]) - 1),
                 "size_ci_low": 100 * (np.exp(s.conf_int().loc["session_size", 0]) - 1), "size_ci_high": 100 * (np.exp(s.conf_int().loc["session_size", 1]) - 1),
                 "lognormal_median": scale, "lognormal_sigma": sigma})
save(pd.DataFrame(rows).round(3), "distribution_by_version.csv", index=False)

# ---------------------------------------------------------------- 10. which rows does V3 lose, by session size?
bins = pd.cut(kept.session_size, [0, 12, 15, 18, 21, 40], labels=["up to 12", "13-15", "16-18", "19-21", "22+"])
share = kept.groupby(bins, observed=True).agg(
    rows=("record_id", "size"), in_v3_pct=("in_v3_measurement_aware", lambda s: 100 * s.mean()),
    ended_at_payment_nonfinal_pct=("is_pay_mid", lambda s: 100 * s.mean()), mean_all=("serv_time_min", "mean"))
share["mean_v3"] = kept[kept.in_v3_measurement_aware].groupby(bins[kept.in_v3_measurement_aware], observed=True).serv_time_min.mean()
save(share.round(2).rename_axis("patients_in_session"), "v3_coverage_by_session_size.csv")

for name in ["position_from_end", "adjusted_differences", "morning_afternoon_final", "payment_delay", "final_as_consult_plus_delay",
             "missing_payment_mechanism", "distribution_by_version", "v3_coverage_by_session_size", "same_patient_final_extra"]:
    print(f"\n--- {name}\n" + pd.read_csv(TAB / f"{name}.csv").to_string(index=False))
