"""Step 4: Problem 2. How were patients booked, and does a fixed or a workload-based pattern fit and work better?

Design, fixed before any result was seen:
  * Appointment and arrival times are not recorded, so the booking pattern is inferred by calibration.
  * Calibrate on Q1-Q3 2018, check on Q4 2018. 2019 is not loaded.
  * Each setting replays the real sessions (real size, real order) under one booking pattern and one punctuality.
    Simulated sessions are recorded the way the clinic records them, then compared with the observed ones.
  * Distance: root mean square of (simulated - observed) / bootstrap standard error of the observed value, over 14
    targets: idle gaps, visible idle minutes, share of sessions with no gap, span of starts, plus idle minutes and
    span in each of five session-size groups. Below about 1 means the difference is within sampling noise.
  * Families compared on equal terms: fixed window, fixed slot, workload window (a + b x patients), published template.
  * Waiting is counted from the later of arrival and appointment, so choosing to come early does not count as waiting.
  * Baseline rule: keep the fixed window unless the workload window beats it by more than 0.1 on Q1-Q3, because it has fewer settings.
  * Clinic staff say almost all patients arrive no later than their appointment. The best statistical fit may disagree, so a
    staff-informed baseline is also calibrated: the best fixed window among settings where at most 10% of patients arrive late.
"""
import os
for var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[var] = "1"
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "simulation"))
from sim_core import SESSION_MINUTES, World, booked_times, measure_like_the_clinic, outcomes, run_queue  # noqa: E402

TAB = HERE / "tables"
TAB.mkdir(exist_ok=True)
GRID_REPS, FINAL_REPS, JOBS = 5, 40, 18
BINS, BIN_NAMES = [0, 12, 15, 18, 21, 40], ["up to 12", "13-15", "16-18", "19-21", "22+"]

sessions = pd.read_csv(HERE.parent / "data/processed/sessions.csv")
sessions = sessions[sessions.split == "train"].set_index("session")
assert sessions.calendar_year.eq(2018).all()
sessions["size_bin"] = pd.cut(sessions.n_all, BINS, labels=BIN_NAMES)
CAL = sessions.index[sessions.rolling_block <= 3].tolist()
CHECK = sessions.index[sessions.rolling_block == 4].tolist()
world = World(sessions=sessions.index.tolist())


def simulate(family, value, mu, sd, ids, reps):
    rows = []
    for session in ids:
        n = world.sessions[session]["n"]
        appointment = booked_times(n, family, value)
        for rep in range(reps):
            draw = world.draw(session, rep)
            arrival = appointment + mu + sd * draw["z"]
            start, end = run_queue(arrival, draw["service"])
            rows.append({"session": session, "rep": rep, **outcomes(appointment, arrival, start, end, draw["service"]),
                         **measure_like_the_clinic(start, end, draw["delay"])})
    return pd.DataFrame(rows)


def target_values(frame, gaps, idle, span, sizes):
    values = {"idle gaps per session": frame[gaps].mean(), "visible idle minutes": frame[idle].mean(),
              "share with no gap": (frame[gaps] == 0).mean(), "span of starts": frame[span].mean()}
    grouped = frame.groupby(sizes, observed=True)
    for name in BIN_NAMES:
        part = grouped.get_group(name)
        values[f"idle, {name}"] = part[idle].mean()
        values[f"span, {name}"] = part[span].mean()
    return pd.Series(values)


def observed(ids):
    return target_values(sessions.loc[ids], "idle_gaps", "idle_min", "span_of_starts_min", "size_bin")


def simulated(frame):
    with_bin = frame.join(sessions[["size_bin"]], on="session")
    return target_values(with_bin, "idle_gaps", "visible_idle_min", "span_of_starts_min", "size_bin")


def bootstrap_se(ids):
    rng = np.random.default_rng(1)
    part = sessions.loc[ids]
    draws = [target_values(part.iloc[rng.integers(0, len(part), len(part))], "idle_gaps", "idle_min", "span_of_starts_min", "size_bin") for _ in range(600)]
    return pd.DataFrame(draws).std()


obs_cal, se_cal = observed(CAL), bootstrap_se(CAL)
obs_check, se_check = observed(CHECK), bootstrap_se(CHECK)


def distance(sim, obs, se):
    return float(np.sqrt((((sim - obs) / se) ** 2).mean()))


def grid_point(family, value, mu, sd):
    frame = simulate(family, value, mu, sd, CAL, GRID_REPS)
    return {"family": family, "value": str(value), "mu": mu, "sd": sd, "distance": distance(simulated(frame), obs_cal, se_cal),
            "mean_wait": frame.mean_wait.mean(), "idle_min": frame.idle_min.mean(), "overtime_min": frame.overtime_min.mean()}


patterns = [("fixed window", w) for w in range(170, 251, 10)] + \
           [("fixed slot", s) for s in [10, 11, 12, 13, 14, 15]] + \
           [("workload window", (a, b)) for a in [130, 145, 160, 175, 190] for b in [1.5, 2, 3, 4, 4.5, 6]] + [("published template", None)]
punctuality = list(itertools.product([-30, -20, -15, -10, -5, 0, 5, 10, 15], [5, 10, 15, 20, 25, 30, 35]))
points = [(f, v, m, s) for (f, v), (m, s) in itertools.product(patterns, punctuality)]
print("settings:", len(points), flush=True)
grid = pd.DataFrame(Parallel(n_jobs=JOBS)(delayed(grid_point)(*p) for p in points)).sort_values("distance")
grid.round(3).to_csv(TAB / "calibration_grid.csv", index=False, lineterminator="\n")
print(grid.head(12).round(2).to_string(index=False), flush=True)


def parse(row):
    value = row.value
    if row.family == "workload window":
        return tuple(float(x) for x in value.strip("()").split(","))
    return None if row.family == "published template" else float(value)


# ---------------------------------------------------------------- best of each family, with more replications
def evaluate(family, value, mu, sd, label):
    cal = simulate(family, value, mu, sd, CAL, FINAL_REPS)
    check = simulate(family, value, mu, sd, CHECK, FINAL_REPS)
    sim_cal, sim_check = simulated(cal), simulated(check)
    both = pd.concat([cal, check])
    return {"pattern": label, "family": family, "value": str(value), "mu": mu, "sd": sd,
            "distance_q1_q3": distance(sim_cal, obs_cal, se_cal), "distance_q4": distance(sim_check, obs_check, se_check),
            "idle_gaps_q4": sim_check["idle gaps per session"], "visible_idle_q4": sim_check["visible idle minutes"],
            "no_gap_q4": sim_check["share with no gap"], "span_q4": sim_check["span of starts"],
            "mean_wait": both.mean_wait.mean(), "wait_from_arrival": both.mean_wait_from_arrival.mean(), "p90_wait": both.p90_wait.mean(),
            "over_30_pct": both.over_30_pct.mean(), "average_queue": both.average_queue.mean(), "max_queue": both.max_queue.mean(),
            "idle_min": both.idle_min.mean(), "overtime_min": both.overtime_min.mean(), "end_min": both.end_min.mean(), "utilisation_pct": both.utilisation_pct.mean()}


best_rows = grid.groupby("family", sort=False).head(1)
print(best_rows.round(2).to_string(index=False), flush=True)
grid["late_pct"] = 100 * norm.sf(0, grid.mu, grid.sd)
staff = grid[(grid.family == "fixed window") & (grid.late_pct <= 10)].iloc[0]
jobs = [(r.family, parse(r), r.mu, r.sd, f"Best {r.family}") for r in best_rows.itertuples()]
jobs.append(("fixed window", float(staff.value), float(staff.mu), float(staff.sd), "Staff-informed fixed window"))
family_table = pd.DataFrame(Parallel(n_jobs=JOBS)(delayed(evaluate)(*j) for j in jobs)).sort_values("distance_q1_q3")
family_table.round(3).to_csv(TAB / "best_by_family.csv", index=False, lineterminator="\n")

targets = pd.DataFrame({"observed_q1_q3": obs_cal, "se_q1_q3": se_cal, "observed_q4": obs_check, "se_q4": se_check})
for r, j in zip(family_table.itertuples(), [next(x for x in jobs if x[4] == p) for p in family_table.pattern]):
    targets[f"{r.pattern}, Q4"] = simulated(simulate(j[0], j[1], j[2], j[3], CHECK, FINAL_REPS))
targets.round(2).rename_axis("target").to_csv(TAB / "targets_observed_and_simulated.csv", lineterminator="\n")

# ---------------------------------------------------------------- the four windows the task names
fixed = grid[grid.family == "fixed window"].iloc[0]
base_mu, base_sd = float(fixed.mu), float(fixed.sd)
windows = pd.DataFrame(Parallel(n_jobs=JOBS)(delayed(evaluate)("fixed window", w, base_mu, base_sd, f"{w} minutes") for w in [180, 200, 220, 240]))
windows.round(3).to_csv(TAB / "window_comparison.csv", index=False, lineterminator="\n")

# ---------------------------------------------------------------- how well is the pattern identified?
best_distance = grid.distance.iloc[0]
near = grid[grid.distance <= best_distance + 0.25]
near.round(3).to_csv(TAB / "near_equal_settings.csv", index=False, lineterminator="\n")

# ---------------------------------------------------------------- efficiency: wait against idle + overtime, same punctuality
overall = grid.iloc[0]
mu0, sd0 = float(overall.mu), float(overall.sd)
best_workload = grid[grid.family == "workload window"].iloc[0]
a0, b0 = parse(best_workload)


def curve_point(label, family, value, scale):
    frame = simulate(family, value, mu0, sd0, CAL + CHECK, 20)
    return {"pattern": label, "scale": scale, "booked_mean_min": float(np.mean([booked_times(world.sessions[s]["n"], family, value)[-1] for s in CAL + CHECK])),
            "mean_wait": frame.mean_wait.mean(), "idle_min": frame.idle_min.mean(), "overtime_min": frame.overtime_min.mean(),
            "idle_plus_overtime": (frame.idle_min + frame.overtime_min).mean(), "end_min": frame.end_min.mean()}


scales = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4]
curve_jobs = [("Fixed window", "fixed window", float(fixed.value) * s, s) for s in scales] + [("Workload window", "workload window", (a0 * s, b0 * s), s) for s in scales]
curve = pd.DataFrame(Parallel(n_jobs=JOBS)(delayed(curve_point)(*j) for j in curve_jobs))
curve.round(3).to_csv(TAB / "efficiency_curves.csv", index=False, lineterminator="\n")

# ---------------------------------------------------------------- sensitivity to punctuality, no recalibration
def sensitivity_point(w, mu, sd):
    frame = simulate("fixed window", w, mu, sd, CHECK, 20)
    sim = simulated(frame)
    return {"window": w, "mu": mu, "sd": sd, "distance_q4": distance(sim, obs_check, se_check), "visible_idle": sim["visible idle minutes"], "idle_gaps": sim["idle gaps per session"],
            "mean_wait": frame.mean_wait.mean(), "idle_min": frame.idle_min.mean(), "overtime_min": frame.overtime_min.mean(), "average_queue": frame.average_queue.mean()}


sens_jobs = list(itertools.product([180, 200, 220, 240], [base_mu - 10, base_mu, base_mu + 10], [max(base_sd - 10, 5), base_sd, base_sd + 10]))
sensitivity = pd.DataFrame(Parallel(n_jobs=JOBS)(delayed(sensitivity_point)(*j) for j in sens_jobs))
sensitivity.round(3).to_csv(TAB / "punctuality_sensitivity.csv", index=False, lineterminator="\n")

first_offset = sessions.first_start_offset_min.median()
(HERE / "calibrated_baseline.json").write_text(json.dumps({
    "best_overall": {"family": overall.family, "value": overall.value, "mu": float(overall.mu), "sd": float(overall.sd), "distance": float(overall.distance)},
    "best_fixed_window": {"window": float(fixed.value), "mu": base_mu, "sd": base_sd, "distance": float(fixed.distance)},
    "staff_informed": {"window": float(staff.value), "mu": float(staff.mu), "sd": float(staff.sd), "distance": float(staff.distance), "late_pct": float(staff.late_pct)},
    "best_workload_window": {"a": a0, "b": b0, "mu": float(best_workload.mu), "sd": float(best_workload.sd), "distance": float(best_workload.distance)},
    "median_first_start_after_opening_min": float(first_offset), "session_minutes": SESSION_MINUTES}, indent=2))

pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 80)
print(family_table.round(2).drop(columns=["family", "value"]).T.to_string())
print(windows.round(2).drop(columns=["family", "value", "pattern", "mu", "sd"]).T.to_string())
print("near-equal settings:", len(near), "| wait range", round(near.mean_wait.min(), 1), round(near.mean_wait.max(), 1), "| families", near.family.value_counts().to_dict())
print(near.head(15).round(2).to_string(index=False))
print(pd.read_csv(TAB / "targets_observed_and_simulated.csv").to_string(index=False))
print(curve.round(2).to_string(index=False))
print(sensitivity.round(2).to_string(index=False))
print("median first start offset:", first_offset)
