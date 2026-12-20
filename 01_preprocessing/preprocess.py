"""Step 1b: build the project's single shared dataset from the original Hangu files.

Input : data/raw/Raw_1.csv, Raw_2.csv (the authors' other files are used only to verify the rebuild)
Output: data/processed/consultations.csv   one row per visit, 6,853 rows, nothing deleted
        data/processed/sessions.csv        one row per session, 381 rows
        01_preprocessing/tables/*.csv      the numbers quoted in README.md

Rules that hold throughout:
  * No raw row is deleted. A problem becomes a flag, and each analysis chooses which rows to use.
  * Nothing here is learned from the test period (2019). Duration summaries cover 2018 only.
  * The script stops before writing any data if a check fails, so a finished run means every check passed.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT, TAB = ROOT / "data" / "raw", ROOT / "data" / "processed", Path(__file__).resolve().parent / "tables"
OUT.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

TRAIN_YEAR = 2018          # train on 2018, test on the whole of 2019 (reasons in README.md)
MIN_S, MAX_S = 180, 3600   # the data authors' filter: 3 to 60 minutes

checks = []


def check(name, ok, detail=""):
    checks.append({"check": name, "passed": bool(ok), "detail": str(detail)})
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail != "" else ""))


def seconds(col):
    return pd.to_timedelta(col).dt.total_seconds()


def save(frame, name, **kwargs):
    frame.to_csv(TAB / name, lineterminator="\n", **kwargs)


# ---------------------------------------------------------------- 1. load the original files
raw1 = pd.read_csv(RAW / "Raw_1.csv", dtype={"StartTime": str, "PayTime": str})
raw2 = pd.read_csv(RAW / "Raw_2.csv", keep_default_na=False)
check("Raw_1 has 6,853 visits", len(raw1) == 6853, len(raw1))
check("Raw_2 has one row per patient", not raw2.ID.duplicated().any(), len(raw2))
check("file is in time order inside each session",
      (seconds(raw1.StartTime).groupby(raw1.Session).diff().dropna() >= 0).all())

# ---------------------------------------------------------------- 2. merge, rename, parse
df = raw1.merge(raw2, on="ID", how="left", validate="many_to_one")
check("merge kept every visit", len(df) == len(raw1))
df = df.rename(columns={
    "ID": "patient_id", "Session": "session", "Month": "month", "DayOfWeek": "day_of_week",
    "WorkingDay": "working_day", "AM_PM": "am_pm", "Visit.No": "visit_no", "Gender": "gender",
    "M.Cancer": "main_cancer", "S.Cancer": "secondary_cancer", "StartTime": "start_time",
    "PayTime": "pay_time", "Address": "address"})
df.insert(0, "record_id", np.arange(1, len(df) + 1))
df["address"] = df["address"].fillna("Unknown")
df["start_s"] = seconds(df.start_time).astype(int)
df["pay_s"] = seconds(df.pay_time)
# A stable sort keeps the file's order for the one pair of equal start times.
df = df.sort_values(["session", "start_s"], kind="mergesort").reset_index(drop=True)
check("sorting did not change the file order", (df.record_id.diff().dropna() == 1).all())

# ---------------------------------------------------------------- 3. rebuild ServTime
by_session = df.groupby("session")
df["next_start_s"] = by_session.start_s.shift(-1)
df["gap_to_next_s"] = df.next_start_s - df.start_s
df["start_to_pay_s"] = df.pay_s - df.start_s
df["serv_time_s"] = np.fmin(df.gap_to_next_s, df.start_to_pay_s)   # blank only if both are missing
df["serv_time_min"] = (df.serv_time_s / 60).round(4)

authors = pd.read_csv(RAW / "Merged_ServiceTime.csv", keep_default_na=False, na_values=[""])
authors_serv = pd.to_numeric(authors.ServTime, errors="coerce").to_numpy(float)
check("rebuilt ServTime equals the authors' value on all rows, including blanks",
      np.array_equal(df.serv_time_s.to_numpy(float), authors_serv, equal_nan=True),
      f"{df.serv_time_s.notna().sum()} values, {df.serv_time_s.isna().sum()} blank")
check("merged address equals the authors' value on all rows",
      (df.address.replace("Unknown", "NA").to_numpy() == authors.Address.to_numpy()).all())

# ---------------------------------------------------------------- 4. the authors' filter, as a label
df["filter_reason"] = np.select(
    [df.serv_time_s.isna(), df.visit_no.isna(), df.serv_time_s < MIN_S, df.serv_time_s > MAX_S],
    ["no_end_time", "no_visit_no", "under_3_min", "over_60_min"], "kept")
df["author_kept"] = df.filter_reason == "kept"
data_csv = pd.read_csv(RAW / "Data.csv", keep_default_na=False, na_values=[""], dtype={"StartTime": str})
key = ["ID", "Session", "StartTime"]
mine = df.loc[df.author_kept, ["patient_id", "session", "start_time", "serv_time_s"]]
mine.columns = [*key, "ServTime"]
joined = mine.merge(data_csv[[*key, "ServTime"]], on=key, how="outer", indicator=True, suffixes=("", "_authors"))
check("kept rows are exactly the authors' Data.csv", (joined._merge == "both").all() and len(mine) == 6637, len(mine))
check("kept rows have the authors' ServTime", (joined.ServTime == joined.ServTime_authors).all())

# ---------------------------------------------------------------- 5. position and how each record ended
df["is_true_last"] = df.next_start_s.isna()
df["position"] = by_session.cumcount() + 1
df["session_size"] = by_session.record_id.transform("size")
df["session_size_kept"] = df.author_kept.groupby(df.session).transform("sum")
df["next_patient_filtered"] = (~by_session.author_kept.shift(-1, fill_value=True).astype(bool)) & ~df.is_true_last
df["prev_visit_short"] = by_session.filter_reason.shift(1).eq("under_3_min")
df["end_class"] = np.select(
    [df.is_true_last & df.pay_s.isna(), df.is_true_last, df.pay_s.isna(), df.pay_s < df.next_start_s],
    ["no_end_observed", "payment_final", "next_start_no_pay", "payment_nonfinal"], "next_start")
df["idle_after_s"] = (df.gap_to_next_s - df.serv_time_s).where(~df.is_true_last)

# ---------------------------------------------------------------- 6. simple patient fields and data flags
df["first_visit"] = df.visit_no.eq(1)
df["any_cancer"] = df.main_cancer | df.secondary_cancer
df["repeat_in_session"] = df.duplicated(["session", "patient_id"], keep=False)
by_patient = df.groupby("patient_id")
df["visit_no_step"] = by_patient.visit_no.diff()
earlier_rows = by_patient.cumcount()
df["history_left_censored"] = (earlier_rows == 0) & (df.visit_no > 1)
# A falling number or a return to visit 1 starts a new course of treatment for the same patient.
new_episode = (df.visit_no_step < 0) | (df.first_visit & (earlier_rows > 0))
df["episode_index"] = new_episode.groupby(df.patient_id).cumsum() + 1

# ---------------------------------------------------------------- 7. calendar
s = df.groupby("session").agg(month=("month", "first"), day_of_week=("day_of_week", "first"), am_pm=("am_pm", "first"))
s["month_index"] = (s.month != s.month.shift()).cumsum()
check("sessions run through 24 calendar months", s.month_index.max() == 24, s.month_index.max())
s["calendar_year"] = np.where(s.month_index <= 12, 2018, 2019)   # the data paper says the data covers 2018 and 2019
s["study_quarter"] = (s.month_index - 1) // 3 + 1

clinic_day, status, day, i, ordered = {}, {}, 0, 0, list(s.index)
while i < len(ordered):                           # morning + next afternoon, same weekday and month
    day += 1
    a, b = ordered[i], ordered[i + 1] if i + 1 < len(ordered) else None
    pair = b is not None and s.am_pm[a] == "morning" and s.am_pm[b] == "afternoon" \
        and s.day_of_week[a] == s.day_of_week[b] and s.month[a] == s.month[b]
    clinic_day[a], status[a] = day, "paired" if pair else "single"
    if pair:
        clinic_day[b], status[b] = day, "paired"
    i += 2 if pair else 1
s["clinic_day_candidate"], s["clinic_day_status"] = pd.Series(clinic_day), pd.Series(status)

# ---------------------------------------------------------------- 8. fixed split and folds
s["split"] = np.where(s.calendar_year == TRAIN_YEAR, "train", "test")
s["inner_split"] = pd.Series(np.select([s.study_quarter <= 3, s.study_quarter == 4], ["fit", "val"], ""), index=s.index)
s["rolling_block"] = s.study_quarter.where(s.split == "train").astype("Int64")
df = df.join(s[["month_index", "calendar_year", "study_quarter", "clinic_day_candidate", "clinic_day_status",
                "split", "inner_split", "rolling_block"]], on="session")

# ---------------------------------------------------------------- 9. the three data versions for Problem 1
df["in_v1_original"] = df.author_kept
df["in_v2_no_final"] = df.author_kept & ~df.is_true_last
df["in_v3_measurement_aware"] = df.author_kept & (df.end_class == "next_start") & ~df.prev_visit_short

# ---------------------------------------------------------------- 10. session table
kept = df[df.author_kept]
last = df[df.is_true_last].set_index("session")
grouped = df.groupby("session")
sess = s.drop(columns=["month", "day_of_week", "am_pm"]).join(grouped.agg(
    month=("month", "first"), day_of_week=("day_of_week", "first"), working_day=("working_day", "first"),
    am_pm=("am_pm", "first"), n_all=("record_id", "size"), first_start_s=("start_s", "min"),
    last_start_s=("start_s", "max"), first_visit_share=("first_visit", "mean")))
sess["n_kept"] = kept.groupby("session").size()
for reason in ["under_3_min", "over_60_min", "no_end_time", "no_visit_no"]:
    sess[f"n_{reason}"] = df[df.filter_reason == reason].groupby("session").size().reindex(sess.index, fill_value=0)
nominal = np.where(sess.am_pm == "morning", 8.5 * 3600, 14.5 * 3600)
sess["first_start_offset_min"] = ((sess.first_start_s - nominal) / 60).round(2)
sess["span_of_starts_min"] = ((sess.last_start_s - sess.first_start_s) / 60).round(2)
sess["idle_gaps"] = df[df.idle_after_s > 0].groupby("session").size().reindex(sess.index, fill_value=0)
sess["idle_min"] = (df.groupby("session").idle_after_s.sum() / 60).round(2)
# Session end is usable only when the last visit has a sound end. It still includes the payment delay.
sess["last_end_s"] = (last.start_s + last.serv_time_s).where(last.author_kept)
sess["session_length_min"] = ((sess.last_end_s - sess.first_start_s) / 60).round(2)
sess = sess.reset_index()
sess["first_visit_share"] = sess.first_visit_share.round(4)
sess = sess[["session", "split", "inner_split", "rolling_block", "month", "month_index", "calendar_year", "study_quarter",
             "day_of_week", "working_day", "am_pm", "clinic_day_candidate", "clinic_day_status", "n_all", "n_kept",
             "n_under_3_min", "n_over_60_min", "n_no_end_time", "n_no_visit_no", "first_visit_share", "first_start_s",
             "last_start_s", "first_start_offset_min", "span_of_starts_min", "idle_gaps", "idle_min", "last_end_s",
             "session_length_min"]]

# ---------------------------------------------------------------- 11. checks
check("no row lost", len(df) == 6853 and df.record_id.is_unique)
check("every record has one end class", df.end_class.notna().all())
check("ServTime never exceeds the gap to the next start", not (df.serv_time_s > df.gap_to_next_s).any())
check("ServTime never exceeds the time to payment", not (df.serv_time_s > df.start_to_pay_s).any())
check("visible idle time follows payment-ended records, and only those",
      (df.idle_after_s.fillna(0) > 0).eq(df.end_class == "payment_nonfinal").all())
check("no payment before the consultation start", not (df.start_to_pay_s < 0).any())
check("each session has exactly one true last visit", (df.groupby("session").is_true_last.sum() == 1).all())
check("split has 187 training and 194 test sessions", ((s.split == "train").sum(), (s.split == "test").sum()) == (187, 194))
check("no clinic day crosses the split", (s.groupby("clinic_day_candidate").split.nunique() == 1).all())
check("rolling blocks cover the training sessions only",
      s[s.split == "train"].rolling_block.notna().all() and s[s.split == "test"].rolling_block.isna().all())
check("data versions are nested (V3 inside V2 inside V1)",
      not (df.in_v2_no_final & ~df.in_v1_original).any() and not (df.in_v3_measurement_aware & ~df.in_v2_no_final).any())
check("190 candidate morning-afternoon pairs", (s.clinic_day_status == "paired").sum() == 380)
check("session table row counts match the visit table", sess.n_all.sum() == len(df) and sess.n_kept.sum() == 6637)

save(pd.DataFrame(checks), "validation_checks.csv", index=False)
if not all(c["passed"] for c in checks):
    raise SystemExit("A check failed, so no data files were written. See tables/validation_checks.csv")

# ---------------------------------------------------------------- 12. save the datasets
visit_columns = [
    "record_id", "patient_id", "session", "split", "inner_split", "rolling_block",
    "position", "session_size", "session_size_kept", "is_true_last",
    "month", "month_index", "calendar_year", "study_quarter", "day_of_week", "working_day", "am_pm",
    "clinic_day_candidate", "clinic_day_status",
    "visit_no", "visit_no_step", "episode_index", "first_visit", "gender", "main_cancer", "secondary_cancer",
    "any_cancer", "address", "start_time", "pay_time", "start_s", "pay_s", "next_start_s", "gap_to_next_s", "start_to_pay_s",
    "serv_time_s", "serv_time_min", "end_class", "idle_after_s", "next_patient_filtered", "prev_visit_short",
    "author_kept", "filter_reason", "repeat_in_session", "history_left_censored",
    "in_v1_original", "in_v2_no_final", "in_v3_measurement_aware"]
for column in ["pay_s", "next_start_s", "gap_to_next_s", "start_to_pay_s", "serv_time_s", "idle_after_s", "visit_no", "visit_no_step"]:
    df[column] = df[column].astype("Int64")
df[visit_columns].to_csv(OUT / "consultations.csv", index=False, lineterminator="\n")
sess["last_end_s"] = sess.last_end_s.astype("Int64")
sess.to_csv(OUT / "sessions.csv", index=False, lineterminator="\n")


# ---------------------------------------------------------------- 13. tables quoted in the documentation
def duration_stats(frame):
    t = frame[frame.split == "train"].serv_time_min
    return {"train_mean_min": round(t.mean(), 2), "train_median_min": round(t.median(), 2)}


rows = [{"reason": r, "rows": len(g), "train_rows": int((g.split == "train").sum()), "test_rows": int((g.split == "test").sum())}
        for r, g in df.groupby("filter_reason")]
save(pd.DataFrame(rows).sort_values("rows", ascending=False), "filter_summary.csv", index=False)

rows = [{"end_class": c, "all_rows": len(g), "kept_rows": int(g.author_kept.sum()), **duration_stats(g[g.author_kept])}
        for c, g in df.groupby("end_class")]
save(pd.DataFrame(rows).sort_values("all_rows", ascending=False), "end_class_summary.csv", index=False)

rows = [{"version": name, "rows": int(df[col].sum()), "train_rows": int((df[col] & (df.split == "train")).sum()),
         "test_rows": int((df[col] & (df.split == "test")).sum()), **duration_stats(df[df[col]])}
        for name, col in [("V1 original", "in_v1_original"), ("V2 final excluded", "in_v2_no_final"),
                          ("V3 measurement-aware", "in_v3_measurement_aware")]]
save(pd.DataFrame(rows), "data_versions.csv", index=False)

rows = [{"period": name, "sessions": int(p.session.nunique()), "visits": len(p), "kept_visits": int(p.author_kept.sum()),
         "patients": int(p.patient_id.nunique())}
        for name, p in [("train 2018", df[df.split == "train"]), ("test 2019", df[df.split == "test"])]]
save(pd.DataFrame(rows), "split_summary.csv", index=False)

# What the released (filtered) file hides. Both columns describe the data, 2018 sessions only.
released = kept.assign(next_rel=kept.groupby("session").start_s.shift(-1))
released["idle"] = (released.next_rel - released.start_s - released.serv_time_s).clip(lower=0) / 60
released_2018 = released[released.split == "train"].groupby("session").idle.agg(gaps=lambda x: (x > 0).sum(), minutes="sum")
train_s = sess[sess.split == "train"]
save(pd.DataFrame([
    {"measure": "patients per session", "released_file": round(train_s.n_kept.mean(), 2), "full_list": round(train_s.n_all.mean(), 2)},
    {"measure": "idle gaps per session", "released_file": round(released_2018.gaps.mean(), 2), "full_list": round(train_s.idle_gaps.mean(), 2)},
    {"measure": "idle minutes per session", "released_file": round(released_2018.minutes.mean(), 2), "full_list": round(train_s.idle_min.mean(), 2)},
    {"measure": "share of sessions with no idle gap", "released_file": round((released_2018.gaps == 0).mean(), 3),
     "full_list": round((train_s.idle_gaps == 0).mean(), 3)},
]), "filter_effect_on_sessions_2018.csv", index=False)

ends_next = released.serv_time_s == (released.next_rel - released.start_s)
ends_pay = (released.serv_time_s == released.start_to_pay_s) & ~ends_next
steps = df.visit_no_step.dropna()
irregular = {
    "visits with no payment time": int(df.pay_s.isna().sum()),
    "visits with no visit number": int(df.visit_no.isna().sum()),
    "visits with unknown address": int((df.address == "Unknown").sum()),
    "patients with unknown address": int(df[df.address == "Unknown"].patient_id.nunique()),
    "patients in total": int(df.patient_id.nunique()),
    "same patient twice in one session (visits)": int(df.repeat_in_session.sum()),
    "pairs of visits with equal start times": int((df.gap_to_next_s == 0).sum()),
    "patient steps with a falling visit number": int((steps < 0).sum()),
    "patients with a falling visit number": int(df[df.visit_no_step < 0].patient_id.nunique()),
    "patient steps with a repeated visit number": int((steps == 0).sum()),
    "patient steps jumping by more than 1": int((steps > 1).sum()),
    "patients entering the data above visit 1": int(df.history_left_censored.sum()),
    "patients with more than one episode": int((df.groupby("patient_id").episode_index.max() > 1).sum()),
    "kept visits whose next patient was filtered": int((df.author_kept & df.next_patient_filtered).sum()),
    "released-file rows with an unexplained end": int((~ends_next & ~ends_pay).sum()),
    "released-file last rows that are not truly last": int((released.next_rel.isna() & ~released.is_true_last).sum()),
    "true last rows inside the released file": int((df.author_kept & df.is_true_last).sum()),
    "payments over 3 hours after start": int((df.start_to_pay_s > 3 * 3600).sum()),
    "morning visits starting at or after 13:00": int(((df.am_pm == "morning") & (df.start_s >= 13 * 3600)).sum()),
    "patients whose cancer flag changes": int((df.groupby("patient_id").main_cancer.nunique().gt(1) |
                                               df.groupby("patient_id").secondary_cancer.nunique().gt(1)).sum()),
}
save(pd.Series(irregular, name="count").rename_axis("item"), "irregularities.csv")

save(pd.DataFrame([{"file": p.name, "rows": sum(1 for _ in p.open()) - 1, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                   for p in [OUT / "consultations.csv", OUT / "sessions.csv"]]), "output_hashes.csv", index=False)
print(f"\nAll {len(checks)} checks passed. Wrote {len(df)} visits and {len(sess)} sessions.")
