"""Step 7b: the final simulation results, using only frozen choices.

Usage: python final_simulation.py --dry-run   uses Q4 2018 and dry_run/predictions.csv. No 2019 duration is used.
       python final_simulation.py             uses 2019 and results/predictions.csv. Run once, after final_models.py.

Nothing is recalibrated or tuned here. The booking patterns and punctuality come from Step 4, and the slot scales from Step 5.
Sections: A check the simulation against what was observed; B booking-window sensitivity (Problem 2);
C service-time sources (RQ2); D scheduling policies across arrival scenarios (RQ3); E the hypothetical full day.
"""
import os
for var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[var] = "1"
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "simulation"))
from policies import COSTS, POLICIES, SCENARIOS, ServiceSources, add_costs, group_levels, paired_interval, run_full_day, run_policy, run_source  # noqa: E402
from sim_core import World, booked_times, measure_like_the_clinic, outcomes, run_queue  # noqa: E402

DRY = "--dry-run" in sys.argv
OUT = HERE / ("dry_run" if DRY else "results")
REPS, JOBS = (8 if DRY else 40), 18
scales = json.loads((ROOT / "05_scheduling/chosen_scales.json").read_text())
BOOKING = {"Calibrated: 190-minute window, leaning late": ("fixed window", 190, 15, 20), "Staff-informed: 240-minute window, early": ("fixed window", 240, -15, 10)}
BY_NAME = {p["name"]: p for p in POLICIES}
CURRENT = POLICIES[0]["name"]
LUNCH = {"Real timetable: afternoon at 14:30": (360, 30), "Afternoon at 13:30, 45-minute lunch": (300, 45), "Afternoon at 13:00, 30-minute lunch": (270, 30)}
FULL_DAY_POLICIES = [CURRENT, "Model A: one slot length", "Model B: group slots", "Model C: individual slots"]
BINS, BIN_NAMES = [0, 12, 15, 18, 21, 40], ["up to 12", "13-15", "16-18", "19-21", "22+"]

sessions = pd.read_csv(ROOT / "data/processed/sessions.csv").set_index("session")
sessions["size_bin"] = pd.cut(sessions.n_all, BINS, labels=BIN_NAMES)
table = pd.read_csv(OUT / "predictions.csv")
ids = sorted(table.session.unique().tolist())
sessions = sessions.loc[ids]
assert DRY or sessions.calendar_year.eq(2019).all()
assert not DRY or sessions.calendar_year.eq(2018).all()
predictions = {s: g.sort_values("position") for s, g in table.groupby("session")}
world = World(sessions=ids)
for s in ids:
    assert (predictions[s].record_id.to_numpy() == world.sessions[s]["record_id"]).all()
rolling = pd.read_csv(ROOT / "03_models/rolling_predictions_2018.csv")
sources = ServiceSources(world, rolling, [2, 3] if DRY else [2, 3, 4])
levels = group_levels(table.sort_values(["session", "position"]))


def values(frame, gaps, idle, span, sizes):
    out = {"idle gaps per session": frame[gaps].mean(), "visible idle minutes": frame[idle].mean(), "share with no gap": (frame[gaps] == 0).mean(), "span of starts": frame[span].mean()}
    for name, part in frame.groupby(sizes, observed=True):
        out[f"idle, {name}"], out[f"span, {name}"] = part[idle].mean(), part[span].mean()
    return pd.Series(out)


observed = values(sessions, "idle_gaps", "idle_min", "span_of_starts_min", "size_bin")
rng = np.random.default_rng(1)
se = pd.DataFrame([values(sessions.iloc[rng.integers(0, len(sessions), len(sessions))], "idle_gaps", "idle_min", "span_of_starts_min", "size_bin") for _ in range(600)]).std()


def simulated(frame):
    return values(frame.join(sessions[["size_bin"]], on="session"), "idle_gaps", "visible_idle_min", "span_of_starts_min", "size_bin")


def distance(sim):
    return float(np.sqrt((((sim - observed) / se) ** 2).mean()))


def one_booking(family, value, mu, sd, session, rep):
    n = world.sessions[session]["n"]
    draw = world.draw(session, rep)
    appointment = booked_times(n, family, value)
    arrival = appointment + mu + sd * draw["z"]
    start, end = run_queue(arrival, draw["service"])
    return {"session": session, "rep": rep, **outcomes(appointment, arrival, start, end, draw["service"]), **measure_like_the_clinic(start, end, draw["delay"])}


def booking_frame(family, value, mu, sd):
    return pd.DataFrame([one_booking(family, value, mu, sd, s, r) for s in ids for r in range(REPS)])


# ---------------------------------------------------------------- A. check against what was observed
check = pd.DataFrame({"observed": observed, "standard_error": se})
rows = []
for label, setting, frame in zip(BOOKING, BOOKING.values(), Parallel(n_jobs=JOBS)(delayed(booking_frame)(*b) for b in BOOKING.values())):
    sim = simulated(frame)
    check[label] = sim
    rows.append({"baseline": label, "distance": distance(sim), "mean_wait": frame.mean_wait.mean(), "idle_min": frame.idle_min.mean(), "overtime_min": frame.overtime_min.mean(), "average_queue": frame.average_queue.mean()})
check.round(2).rename_axis("target").to_csv(OUT / "simulation_check.csv", lineterminator="\n")
pd.DataFrame(rows).round(3).to_csv(OUT / "simulation_check_summary.csv", index=False, lineterminator="\n")

# ---------------------------------------------------------------- B. the four windows, with no recalibration
jobs = [(w, mu, sd, label) for w in [180, 200, 220, 240] for label, (_, _, mu, sd) in BOOKING.items()]


def window_row(w, mu, sd, label):
    frame = booking_frame("fixed window", w, mu, sd)
    sim = simulated(frame)
    return {"window": w, "punctuality": label.split(":")[0], "mu": mu, "sd": sd, "distance": distance(sim), "idle_gaps": sim["idle gaps per session"], "visible_idle": sim["visible idle minutes"],
            "span": sim["span of starts"], "mean_wait": frame.mean_wait.mean(), "average_queue": frame.average_queue.mean(), "idle_min": frame.idle_min.mean(), "overtime_min": frame.overtime_min.mean()}


pd.DataFrame(Parallel(n_jobs=JOBS)(delayed(window_row)(*j) for j in jobs)).round(3).to_csv(OUT / "window_sensitivity.csv", index=False, lineterminator="\n")

# ---------------------------------------------------------------- C. RQ2: where durations come from
SOURCE_NAMES = ["Replay: real durations", "Model A: one distribution", "Model B: group distributions", "Model C: prediction with noise"]


def source_row(name, label):
    _, value, mu, sd = BOOKING[label]
    frame = pd.DataFrame([run_source(sources, name, s, r, predictions[s], levels[s], value, mu, sd) for s in ids for r in range(REPS)])
    sim = simulated(frame)
    per_session = frame.groupby("session").span_of_starts_min.mean()
    return {"source": name, "baseline": label.split(":")[0], "distance": distance(sim), "idle_gaps": sim["idle gaps per session"], "visible_idle": sim["visible idle minutes"], "span": sim["span of starts"],
            "span_error_by_session": (per_session - sessions.span_of_starts_min).abs().mean(), "span_correlation": per_session.corr(sessions.span_of_starts_min), "mean_wait": frame.mean_wait.mean()}


pd.DataFrame(Parallel(n_jobs=JOBS)(delayed(source_row)(n, b) for n in SOURCE_NAMES for b in BOOKING)).round(3).to_csv(OUT / "service_sources.csv", index=False, lineterminator="\n")


# ---------------------------------------------------------------- D. RQ3: scheduling policies
def policy_frame(policy, scenario):
    frame = pd.DataFrame([run_policy(world, predictions, policy, scales[policy["name"]], scenario, s, r) for s in ids for r in range(REPS)])
    frame["policy"], frame["scenario"] = policy["name"], scenario
    return add_costs(frame)


frames = pd.concat(Parallel(n_jobs=JOBS)(delayed(policy_frame)(p, s) for p in POLICIES for s in SCENARIOS))
metrics = ["booked_min", "mean_wait", "mean_wait_from_arrival", "p90_wait", "over_30_pct", "idle_min", "overtime_min", "average_queue", "max_queue", "utilisation_pct", "end_min", *[f"cost_{c}" for c in COSTS]]
frames.groupby(["scenario", "policy"], sort=False)[metrics].mean().round(3).to_csv(OUT / "policy_summary.csv", lineterminator="\n")
rows = []
for scenario in SCENARIOS:
    part = frames[frames.scenario == scenario]
    for metric in ["mean_wait", "idle_min", "overtime_min", *[f"cost_{c}" for c in COSTS]]:
        for reference in [CURRENT, "Equal slots, tuned window", "Model A: one slot length", "Model B: group slots"]:
            rows.append(paired_interval(part, reference, metric).assign(scenario=scenario, reference=reference))
pd.concat(rows).round(3).to_csv(OUT / "policy_differences.csv", index=False, lineterminator="\n")


# ---------------------------------------------------------------- E. the hypothetical full day
pairs = sessions[sessions.clinic_day_status == "paired"].groupby("clinic_day_candidate").apply(lambda g: g.index.tolist(), include_groups=False).tolist()
pairs = [p for p in pairs if len(p) == 2]


def day_frame(policy, scenario, lunch):
    opening, minimum = LUNCH[lunch]
    frame = pd.DataFrame([run_full_day(world, predictions, BY_NAME[policy], scales[policy], scenario, a, b, r, opening, minimum) for a, b in pairs for r in range(REPS)])
    frame["policy"], frame["scenario"], frame["lunch"] = policy, scenario, lunch
    return frame


days = pd.concat(Parallel(n_jobs=JOBS)(delayed(day_frame)(p, s, l) for p in FULL_DAY_POLICIES for s in ["Calibrated: leaning late", "Staff-informed: early"] for l in LUNCH))
days["afternoon_delayed"] = days.pm_start_delay > 0.01
summary = days.groupby(["scenario", "lunch", "policy"], sort=False)[["am_end", "lunch_taken", "pm_start_delay", "afternoon_delayed", "am_wait", "pm_wait", "am_idle", "pm_idle", "am_overtime", "pm_overtime", "pm_queue", "pm_util", "day_end"]].mean()
summary["afternoon_delayed"] *= 100
summary.round(3).to_csv(OUT / "full_day_summary.csv", lineterminator="\n")

half = frames[frames.session.isin([b for _, b in pairs]) & frames.policy.isin(FULL_DAY_POLICIES)].groupby(["scenario", "policy"], sort=False)[["mean_wait", "idle_min", "overtime_min"]].mean()
half.round(3).to_csv(OUT / "half_day_afternoons.csv", lineterminator="\n")

rows = []
afternoon = frames[frames.session.isin([b for _, b in pairs])].groupby(["scenario", "policy", "session"])[["mean_wait", "overtime_min"]].mean()
for (scenario, lunch, policy), part in days.groupby(["scenario", "lunch", "policy"], sort=False):
    day_means = part.groupby("afternoon")[["pm_wait", "pm_overtime"]].mean()
    base = afternoon.loc[(scenario, policy)].loc[day_means.index]
    draws = np.random.default_rng(1).integers(0, len(day_means), (2000, len(day_means)))
    extra_wait = (day_means.pm_wait - base.mean_wait).to_numpy()
    extra_over = (day_means.pm_overtime - base.overtime_min).to_numpy()
    rows.append({"scenario": scenario, "lunch": lunch, "policy": policy, "extra_afternoon_wait": extra_wait.mean(), "wait_ci_low": np.percentile(extra_wait[draws].mean(axis=1), 2.5), "wait_ci_high": np.percentile(extra_wait[draws].mean(axis=1), 97.5),
                 "extra_afternoon_overtime": extra_over.mean(), "overtime_ci_low": np.percentile(extra_over[draws].mean(axis=1), 2.5), "overtime_ci_high": np.percentile(extra_over[draws].mean(axis=1), 97.5)})
pd.DataFrame(rows).round(3).to_csv(OUT / "full_day_against_half_day.csv", index=False, lineterminator="\n")

pd.set_option("display.width", 230, "display.max_columns", 30, "display.max_rows", 120, "display.max_colwidth", 44)
for name in ["simulation_check_summary", "window_sensitivity", "service_sources", "full_day_against_half_day"]:
    print(f"\n--- {name}\n" + pd.read_csv(OUT / f"{name}.csv").to_string(index=False))
print(pd.read_csv(OUT / "policy_summary.csv")[["scenario", "policy", "booked_min", "mean_wait", "idle_min", "overtime_min", "average_queue", "cost_Balanced"]].round(1).to_string(index=False))
print(pd.read_csv(OUT / "full_day_summary.csv").round(1).to_string(index=False))
