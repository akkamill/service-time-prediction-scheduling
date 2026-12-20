"""Scheduling policies, arrival scenarios and service-time sources, shared by Steps 5 to 7.

A prediction sets the appointment slot. What plays out in the queue is the patient's duration from the Step 2 rule.
Every policy sees the same patients, durations and punctuality draws, so differences come from the policy.
"""
import numpy as np
import pandas as pd

from sim_core import measure_like_the_clinic, outcomes, run_day, run_queue

SCENARIOS = {"Calibrated: leaning late": (15, 20), "Staff-informed: early": (-15, 10), "On time": (0, 10), "On time but very variable": (0, 30)}
BASELINES = ["Calibrated: leaning late", "Staff-informed: early"]
COSTS = {"Balanced": (5, 5), "Patient first": (0, 5), "Doctor first": (10, 10)}   # (idle weight, overtime weight); waiting weighs 1 per patient-minute

POLICIES = [
    {"name": "Current: equal slots, 190-minute window", "kind": "window", "window": 190, "tuned": False},
    {"name": "Equal slots, tuned window", "kind": "window", "window": 190, "tuned": True},
    {"name": "Model A: one slot length", "kind": "pred", "column": "pred_a", "tuned": True},
    {"name": "Model B: group slots", "kind": "pred", "column": "pred_b", "tuned": True},
    {"name": "Model C: individual slots", "kind": "pred", "column": "pred_mean", "tuned": True},
    {"name": "Model C: 60th percentile slots", "kind": "pred", "column": "pred_q60", "tuned": True},
    {"name": "Model B: short visits first", "kind": "pred", "column": "pred_b", "tuned": True, "short_first": True},
    {"name": "Model C: short visits first", "kind": "pred", "column": "pred_mean", "tuned": True, "short_first": True},
    {"name": "Perfect knowledge", "kind": "perfect", "tuned": True},
]
SCALES = np.round(np.arange(0.70, 1.56, 0.05), 2)


def plan(policy, scale, n, predicted, service):
    """Returns the booked order and the slot length of each patient, in position order."""
    if policy["kind"] == "window":
        slots = np.full(n, policy["window"] * scale / n)
    elif policy["kind"] == "pred":
        slots = predicted[policy["column"]].to_numpy(float) * scale
    else:
        slots = service * scale
    order = np.argsort(slots, kind="stable") if policy.get("short_first") else np.arange(n)
    return order, slots


def appointments(order, slots):
    return np.concatenate([[0.0], np.cumsum(slots[order])[:-1]])


def run_policy(world, predictions, policy, scale, scenario, session, replication):
    n = world.sessions[session]["n"]
    draw = world.draw(session, replication)
    mu, sd = SCENARIOS[scenario]
    order, slots = plan(policy, scale, n, predictions[session], draw["service"])
    appointment = appointments(order, slots)
    service = draw["service"][order]
    arrival = appointment + mu + sd * draw["z"][order]
    start, end = run_queue(arrival, service)
    return {"session": session, "rep": replication, "booked_min": float(slots.sum()), **outcomes(appointment, arrival, start, end, service)}


def add_costs(frame):
    for name, (idle_weight, overtime_weight) in COSTS.items():
        frame[f"cost_{name}"] = frame.mean_wait * frame.n + idle_weight * frame.idle_min + overtime_weight * frame.overtime_min
    return frame


def paired_interval(frame, reference, metric, n_boot=2000, seed=1):
    """Session-level bootstrap of (policy - reference). Negative is better for costs and waits."""
    means = frame.groupby(["policy", "session"])[metric].mean().unstack("policy")
    draws = np.random.default_rng(seed).integers(0, len(means), (n_boot, len(means)))
    rows = []
    for policy in means.columns:
        difference = (means[policy] - means[reference]).to_numpy()
        boot = difference[draws].mean(axis=1)
        rows.append({"policy": policy, "metric": metric, "difference": difference.mean(), "ci_low": np.percentile(boot, 2.5), "ci_high": np.percentile(boot, 97.5)})
    return pd.DataFrame(rows)


def group_levels(frame):
    """Rank Model B's predicted group across the whole period, so level 1 is the shortest group everywhere."""
    ranks = frame.pred_b.rank(method="dense").astype(int)
    return {s: ranks[g.index].to_numpy() for s, g in frame.groupby("session")}


class ServiceSources:
    """RQ2: what if durations came from Model A, B or C, not from the recorded visits?

    Each source draws durations from earlier data. Pools use V3 rows from the given rolling-prediction blocks.
    """

    def __init__(self, world, rolling, blocks):
        pool = rolling[rolling.rolling_block.isin(blocks) & rolling.in_v3_measurement_aware].copy()
        pool["level"] = pool.groupby("rolling_block").pred_b.transform(lambda s: s.rank(method="dense").astype(int))
        self.world = world
        self.overall = pool.serv_time_min.to_numpy()
        self.by_level = {k: g.serv_time_min.to_numpy() for k, g in pool.groupby("level")}
        self.ratio = (pool.serv_time_min / pool.pred_mean).to_numpy()

    def durations(self, source, session, replication, predicted, levels):
        draw = self.world.draw(session, replication)
        n = self.world.sessions[session]["n"]
        rng = np.random.default_rng([7, session, replication])
        if source == "Replay: real durations":
            service = draw["service"]
        elif source == "Model A: one distribution":
            service = rng.choice(self.overall, n)
        elif source == "Model B: group distributions":
            service = np.array([rng.choice(self.by_level.get(int(k), self.overall)) for k in levels])
        else:
            service = predicted.pred_mean.to_numpy(float) * rng.choice(self.ratio, n)
        return draw, service


def run_source(sources, source, session, replication, predicted, levels, window, mu, sd):
    n = sources.world.sessions[session]["n"]
    draw, service = sources.durations(source, session, replication, predicted, levels)
    appointment = np.arange(n) * window / n
    arrival = appointment + mu + sd * draw["z"]
    start, end = run_queue(arrival, service)
    return {"session": session, "rep": replication, **outcomes(appointment, arrival, start, end, service), **measure_like_the_clinic(start, end, draw["delay"])}


def run_full_day(world, predictions, policy, scale, scenario, morning, afternoon, replication, pm_opening, minimum_lunch):
    """One physician across a morning and its candidate afternoon. Afternoon times use the same day clock."""
    mu, sd = SCENARIOS[scenario]
    parts = []
    for session in (morning, afternoon):
        n = world.sessions[session]["n"]
        draw = world.draw(session, replication)
        order, slots = plan(policy, scale, n, predictions[session], draw["service"])
        appointment = appointments(order, slots)
        parts.append({"appointment": appointment, "service": draw["service"][order], "arrival": appointment + mu + sd * draw["z"][order]})
    am, pm = parts
    pm_appointment, pm_arrival = pm["appointment"] + pm_opening, pm["arrival"] + pm_opening
    a_start, a_end, p_start, p_end, restart = run_day(am["arrival"], am["service"], pm_arrival, pm["service"], pm_opening, minimum_lunch)
    from sim_core import DOCTOR_START
    morning_result = outcomes(am["appointment"], am["arrival"], a_start, a_end, am["service"])
    afternoon_result = outcomes(pm_appointment, pm_arrival, p_start, p_end, pm["service"], opening=pm_opening, closing=pm_opening + 240.0)
    return {"morning": morning, "afternoon": afternoon, "rep": replication,
            "am_wait": morning_result["mean_wait"], "pm_wait": afternoon_result["mean_wait"], "am_end": float(a_end.max()),
            "pm_start_delay": float(restart - (pm_opening + DOCTOR_START)), "lunch_taken": float(restart - a_end.max()),
            "pm_idle": afternoon_result["idle_min"], "pm_overtime": afternoon_result["overtime_min"], "am_overtime": morning_result["overtime_min"],
            "am_idle": morning_result["idle_min"], "am_queue": morning_result["average_queue"], "pm_queue": afternoon_result["average_queue"], "day_end": float(p_end.max()),
            "am_n": len(a_start), "pm_n": len(p_start), "am_util": morning_result["utilisation_pct"], "pm_util": afternoon_result["utilisation_pct"]}
