"""Step 1c: independent check of the saved datasets.

Reads only the output files and the authors' Data.csv and shares no code with preprocess.py.
Run after preprocess.py. It stops with an error if anything disagrees.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
c = pd.read_csv(ROOT / "data/processed/consultations.csv", keep_default_na=False, na_values=[""])
s = pd.read_csv(ROOT / "data/processed/sessions.csv", keep_default_na=False, na_values=[""])
t = pd.read_csv(ROOT / "data/raw/Data.csv", keep_default_na=False, na_values=[""])

# 1. The kept rows must equal the authors' released file, field by field.
k = c[c.author_kept].sort_values(["session", "start_s"]).reset_index(drop=True)
t["s"] = pd.to_timedelta(t.StartTime).dt.total_seconds()
t = t.sort_values(["Session", "s"]).reset_index(drop=True)
fields = {
    "patient": k.patient_id == t.ID, "session": k.session == t.Session, "duration": k.serv_time_s == t.ServTime,
    "visit number": k.visit_no == t["Visit.No"], "gender": k.gender == t.Gender,
    "address": k.address.replace("Unknown", "NA") == t.Address, "month": k.month == t.Month, "weekday": k.day_of_week == t.DayOfWeek,
    "main cancer": k.main_cancer == t["M.Cancer"], "secondary cancer": k.secondary_cancer == t["S.Cancer"]}
for name, same in fields.items():
    assert same.all(), f"field differs from Data.csv: {name}"
print(f"PASS  {len(k)} kept rows equal Data.csv on {len(fields)} fields")

# 2. Recompute duration and end class with plain loops, for every session.
wrong = 0
for _, group in c.groupby("session"):
    rows = group.sort_values("position").to_dict("records")
    for i, r in enumerate(rows):
        nxt = rows[i + 1]["start_s"] if i + 1 < len(rows) else None
        pay = None if pd.isna(r["pay_s"]) else r["pay_s"]
        if nxt is None:
            label = "no_end_observed" if pay is None else "payment_final"
        elif pay is None:
            label = "next_start_no_pay"
        else:
            label = "payment_nonfinal" if pay < nxt else "next_start"
        ends = [x - r["start_s"] for x in (nxt, pay) if x is not None]
        same_duration = pd.isna(r["serv_time_s"]) if not ends else min(ends) == r["serv_time_s"]
        wrong += (label != r["end_class"]) or not same_duration
assert wrong == 0, f"{wrong} records disagree"
print(f"PASS  plain-loop recomputation agrees on all {len(c)} records")

# 3. Tables must agree with each other, and the split must follow the calendar.
assert (c.groupby("session").size().to_numpy() == s.sort_values("session").n_all.to_numpy()).all()
assert (c.split == np.where(c.calendar_year == 2018, "train", "test")).all()
assert c[c.split == "train"].session.max() < c[c.split == "test"].session.min()
print("PASS  session table agrees with visit table, and every 2018 session comes before every 2019 session")
