"""The SimPy queue model shared by Steps 4 to 7.

One physician sees patients one at a time. Times are minutes after the session's opening time, 0 = 08:30 or 14:30.
Patients arrive at appointment + punctuality. The physician is work-conserving: when free, they take the present
patient with the earliest appointment, even if that appointment has not come yet. A late patient does not block others.

`measure_like_the_clinic` then records each simulated session the way the clinic's data does, so simulated and
observed idle gaps are compared with the same instrument.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import simpy

ROOT = Path(__file__).resolve().parents[1]
SESSION_MINUTES = 240.0
DOCTOR_START = 2.0            # median first start after opening in 2018 is about 2 minutes (see step 4 tables)
SEED = 20261102


def run_queue(arrival, service, doctor_start=DOCTOR_START):
    """Half-day queue. Both arrays are in booked order. Returns start and end times in booked order."""
    n = len(arrival)
    t0 = min(0.0, float(arrival.min()))
    env = simpy.Environment(initial_time=t0)
    doctor = simpy.PriorityResource(env, capacity=1)
    start, end = np.full(n, np.nan), np.full(n, np.nan)

    def closed():
        with doctor.request(priority=-1) as request:
            yield request
            yield env.timeout(doctor_start - env.now)

    def patient(i):
        yield env.timeout(arrival[i] - t0)
        with doctor.request(priority=i) as request:
            yield request
            start[i] = env.now
            yield env.timeout(service[i])
            end[i] = env.now

    if doctor_start > t0:
        env.process(closed())
    for i in range(n):
        env.process(patient(i))
    env.run()
    return start, end


def run_day(arrival_am, service_am, arrival_pm, service_pm, pm_opening, minimum_lunch, doctor_start=DOCTOR_START):
    """Full day with one physician. Arrival times use the day's clock, 0 = morning opening.

    The physician finishes the morning list, takes at least `minimum_lunch`, and does not restart before
    `pm_opening + doctor_start`. A morning that runs long therefore delays the afternoon.
    """
    n_am, n_pm = len(arrival_am), len(arrival_pm)
    arrival = np.concatenate([arrival_am, arrival_pm])
    service = np.concatenate([service_am, service_pm])
    n = n_am + n_pm
    t0 = min(0.0, float(arrival.min()))
    env = simpy.Environment(initial_time=t0)
    doctor = simpy.PriorityResource(env, capacity=1)
    start, end = np.full(n, np.nan), np.full(n, np.nan)
    remaining_am = [n_am]
    restart = [np.nan]
    afternoon_open = env.event()

    def closed():
        with doctor.request(priority=-2) as request:
            yield request
            yield env.timeout(doctor_start - env.now)

    def lunch(request):
        yield request
        restart[0] = max(pm_opening + doctor_start, env.now + minimum_lunch)
        yield env.timeout(restart[0] - env.now)
        afternoon_open.succeed()      # waiting afternoon patients join the queue now
        yield env.timeout(0)          # let all of them request, so the doctor then takes them in booked order
        doctor.release(request)

    def patient(i):
        yield env.timeout(arrival[i] - t0)
        if i >= n_am and not afternoon_open.triggered:
            yield afternoon_open      # no afternoon patient is seen before the morning list and lunch are over
        with doctor.request(priority=i) as request:
            yield request
            start[i] = env.now
            yield env.timeout(service[i])
            end[i] = env.now
            if i < n_am:
                remaining_am[0] -= 1
                if remaining_am[0] == 0:          # queued before release, so lunch beats any waiting afternoon patient
                    env.process(lunch(doctor.request(priority=-1)))

    if doctor_start > t0:
        env.process(closed())
    for i in range(n):
        env.process(patient(i))
    env.run()
    return start[:n_am], end[:n_am], start[n_am:], end[n_am:], restart[0]


def outcomes(appointment, arrival, start, end, service, doctor_start=DOCTOR_START, opening=0.0, closing=SESSION_MINUTES):
    """Patient and physician measures for one session or half-day."""
    wait_arrival = start - arrival
    wait_appointment = np.maximum(0.0, start - np.maximum(arrival, appointment))
    last_end = float(end.max())
    work_start = opening + doctor_start
    idle = max(0.0, (last_end - work_start) - float(service.sum()))
    overtime = max(0.0, last_end - closing)

    times = np.concatenate([arrival, start])
    change = np.concatenate([np.ones(len(arrival)), -np.ones(len(start))])
    order = np.lexsort((change, times))
    times, level = times[order], np.cumsum(change[order])
    inside = np.clip(times, opening, last_end)
    average_queue = float((level[:-1] * np.diff(inside)).sum() / max(last_end - opening, 1e-9))
    return {"n": len(start), "mean_wait": float(wait_appointment.mean()), "mean_wait_from_arrival": float(wait_arrival.mean()),
            "p90_wait": float(np.percentile(wait_appointment, 90)), "over_30_pct": float(100 * (wait_appointment > 30).mean()),
            "idle_min": idle, "overtime_min": overtime, "end_min": last_end - opening, "average_queue": average_queue, "max_queue": float(level.max()),
            "utilisation_pct": float(100 * service.sum() / max(last_end - work_start, closing - work_start))}


def measure_like_the_clinic(start, end, payment_delay):
    """Record a simulated session the way the clinic's data does: ServTime = min(next start, payment) - start."""
    order = np.argsort(start, kind="stable")
    s, e = start[order], end[order]
    pay = e + payment_delay[order]
    next_start = np.append(s[1:], np.nan)
    recorded = np.fmin(next_start, pay) - s
    gap = (next_start - s - recorded)[:-1]
    return {"idle_gaps": int((gap > 0).sum()), "visible_idle_min": float(gap[gap > 0].sum()), "span_of_starts_min": float(s[-1] - s[0])}


class World:
    """Real sessions, with durations set by the Step 2 rule and repeatable random draws."""

    def __init__(self, sessions=None, keep_recorded=False):
        """keep_recorded=True is the Step 2 sensitivity check: use any recorded duration of at least 3 minutes."""
        data = pd.read_csv(ROOT / "data/processed/consultations.csv", keep_default_na=False, na_values=[""])
        data = data.sort_values(["session", "position"]).reset_index(drop=True)
        train = data[data.split == "train"]
        pool_rows = train[train.in_v3_measurement_aware]
        self.pools = {key: g.serv_time_min.to_numpy() for key, g in pool_rows.groupby(["first_visit", "any_cancer"])}
        self.pool_all = pool_rows.serv_time_min.to_numpy()
        ordinary = train[train.author_kept & (train.end_class == "next_start")]
        self.payment_pool = ((ordinary.pay_s - ordinary.next_start_s) / 60).to_numpy(float)
        self.sessions = {}
        keep = data if sessions is None else data[data.session.isin(sessions)]
        for session, g in keep.groupby("session"):
            self.sessions[int(session)] = {
                "n": len(g), "recorded": g.serv_time_min.to_numpy(float),
                "use_recorded": (g.serv_time_min >= 3).to_numpy() if keep_recorded else g.in_v3_measurement_aware.to_numpy(),
                "group": list(zip(g.first_visit, g.any_cancer)), "record_id": g.record_id.to_numpy()}

    def draw(self, session, replication):
        """Durations, standard-normal punctuality scores and payment delays. The same inputs give the same draws."""
        info = self.sessions[session]
        rng = np.random.default_rng([SEED, session, replication])
        n = info["n"]
        service = info["recorded"].copy()
        for i in np.flatnonzero(~info["use_recorded"]):
            service[i] = rng.choice(self.pools[info["group"][i]])
        return {"service": service, "z": rng.standard_normal(n), "delay": rng.choice(self.payment_pool, n), "unit": rng.random(n)}


def booked_times(n, family, value):
    """Appointment times for a session of n patients. All families space patients evenly."""
    if family == "fixed window":
        window = value
    elif family == "fixed slot":
        window = value * n
    elif family == "workload window":
        window = value[0] + value[1] * n
    elif family == "published template":
        window = min(15.0 * n, 240.0)        # 16 slots of 15 minutes; longer lists are squeezed into 4 hours
    else:
        raise ValueError(family)
    return np.arange(n) * window / n
