"""Step 1d: evidence behind the filter decisions, using 2018 sessions only.

Answers three questions from the data. Are the visits under 3 minutes real patients? Do they hide
time in the visit after them? Are the visits over 60 minutes long consultations or payment delay?
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
c = pd.read_csv(HERE.parent / "data/processed/consultations.csv", keep_default_na=False, na_values=[""])
c["next_visit_short"] = c.groupby("session").filter_reason.shift(-1).eq("under_3_min")
y = c[c.split == "train"].copy()
short, kept, over = y[y.filter_reason == "under_3_min"], y[y.author_kept], y[y.filter_reason == "over_60_min"]

# Fair comparison for "time hidden in the next visit": only next_start records, so payment delay cannot explain it.
clean = kept[kept.end_class == "next_start"]
after_short, others = clean[clean.prev_visit_short], clean[~clean.prev_visit_short]
late = short.position / short.session_size > 0.8
gap = after_short.serv_time_min.mean() - others.serv_time_min.mean()
gap_se = (after_short.serv_time_min.var() / len(after_short) + others.serv_time_min.var() / len(others)) ** 0.5

# Does a short record cut the previous visit short? Compare within V3-style rows.
v3_like = clean[~clean.prev_visit_short]
before_short, rest = v3_like[v3_like.next_visit_short], v3_like[~v3_like.next_visit_short]
before_gap = before_short.serv_time_min.mean() - rest.serv_time_min.mean()
before_se = (before_short.serv_time_min.var() / len(before_short) + rest.serv_time_min.var() / len(rest)) ** 0.5

rows = {
    "visits under 3 min (2018)": len(short),
    "under 3 min: share with a payment record": round(short.pay_s.notna().mean(), 3),
    "kept visits: share with a payment record": round(kept.pay_s.notna().mean(), 3),
    "under 3 min: share that are first visits": round(short.first_visit.mean(), 3),
    "kept visits: share that are first visits": round(kept.first_visit.mean(), 3),
    "under 3 min: share in the last fifth of the session": round(late.mean(), 3),
    "under 3 min: median minutes from start to payment": round(short.start_to_pay_s.median() / 60, 1),
    "kept visits: median minutes from start to payment": round(kept.start_to_pay_s.median() / 60, 1),
    "next_start visits after a short visit: rows": len(after_short),
    "next_start visits after a short visit: mean min": round(after_short.serv_time_min.mean(), 2),
    "next_start visits after a short visit: median min": round(after_short.serv_time_min.median(), 2),
    "other next_start visits: mean min": round(others.serv_time_min.mean(), 2),
    "other next_start visits: median min": round(others.serv_time_min.median(), 2),
    "extra minutes after a short visit": round(gap, 2),
    "extra minutes, 95% CI low": round(gap - 1.96 * gap_se, 2),
    "extra minutes, 95% CI high": round(gap + 1.96 * gap_se, 2),
    "next_start visits before a short visit: rows": len(before_short),
    "extra minutes before a short visit": round(before_gap, 2),
    "extra minutes before, 95% CI low": round(before_gap - 1.96 * before_se, 2),
    "extra minutes before, 95% CI high": round(before_gap + 1.96 * before_se, 2),
    "visits over 60 min (2018)": len(over),
    "over 60 min, true last, morning": int((over.is_true_last & (over.am_pm == "morning")).sum()),
    "over 60 min: true last patients": int(over.is_true_last.sum()),
    "over 60 min: median minutes": round(over.serv_time_min.median(), 1),
    "over 60 min: longest minutes": round(over.serv_time_min.max(), 1),
    "next_start visits: longest minutes": round(clean.serv_time_min.max(), 1),
}
table = pd.Series(rows, name="value", dtype=object).rename_axis("measure")
table.to_csv(HERE / "tables/filter_evidence_2018.csv", lineterminator="\n")
print(table.to_string())
