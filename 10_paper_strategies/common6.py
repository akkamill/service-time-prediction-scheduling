"""Shared set-up for the scheduling strategies used in the paper (rule-based models, tuned slot profiles).

Imports the project's simulation and Step 8 helpers and only reads them. Nothing outside this folder is changed.
Every 2019 result here is exploratory: the final test on 2019 was already run on 2 November.
Run the scripts from this folder with the packages in ../requirements.txt.
"""
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "09_practical_checks"))
from shared import *  # noqa: E402,F401,F403  (brings numpy, pandas, the simulation, World, plan, dome_profile, visit_table ...)
from sklearn.model_selection import GroupKFold  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

HERE = _HERE
ROOT = HERE.parent
OUT = HERE / "results"
FIG = HERE / "figures"
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
JOBS = 18
SEED = 42

TUNED_SHAPE = json.loads((ROOT / "09_practical_checks/results/item5_chosen.json").read_text())
SHAPE = (TUNED_SHAPE["edge"], TUNED_SHAPE["peak"], TUNED_SHAPE["centre"])

# The two arrival assumptions used to choose slot scales (Step 5), and the four test patterns (Step 6).
BASELINES = ["Calibrated: leaning late", "Staff-informed: early"]
PATTERN_SHORT = {"Calibrated: leaning late": "Late", "Staff-informed: early": "Early", "On time": "On time", "On time but very variable": "Very variable"}


def kmedian_1d(values, k):
    """One-dimensional K-median, as in 03_models/models.py. Returns centres and cut points."""
    values = np.sort(np.asarray(values, float))
    centres = np.quantile(values, (np.arange(k) + 0.5) / k)
    for _ in range(200):
        cuts = (centres[:-1] + centres[1:]) / 2
        groups = np.searchsorted(cuts, values)
        updated = np.array([np.median(values[groups == g]) if (groups == g).any() else centres[g] for g in range(k)])
        if np.allclose(updated, centres):
            break
        centres = updated
    return centres, (centres[:-1] + centres[1:]) / 2


def shaped_slots(values, scale):
    """Slots shaped by the tuned profile from Step 8 (short at the edges, longest 35% of the way through)."""
    n = len(values)
    return np.asarray(values, float) * scale * dome_profile((np.arange(n) + 0.5) / n, *SHAPE)


def booked(slots):
    return np.concatenate([[0.0], np.cumsum(slots)[:-1]])


def simulate(world, session, rep, slots, mu, sd, no_early_start=False):
    """One booked session in recorded order, with the Step 2 duration rule and repeatable draws.

    Same mechanics as policies.run_policy. With no_early_start=True a patient cannot be called before their appointment.
    """
    slots = np.asarray(slots, float)
    appointment = booked(slots)
    draw = world.draw(session, rep)
    service = draw["service"]
    arrival = appointment + mu + sd * draw["z"]
    available = np.maximum(arrival, appointment) if no_early_start else arrival
    start, end = run_queue(available, service)
    out = outcomes(appointment, arrival, start, end, service)
    first = np.array([g[0] for g in world.sessions[session]["group"]], bool)
    wait = np.maximum(0, start - np.maximum(arrival, appointment))
    out["first_wait"] = wait[first].mean() if first.any() else np.nan
    out["started_early_pct"] = float(100 * (start < appointment - 1e-9).mean())
    out["booked_min"] = float(slots.sum())
    return {"session": session, "rep": rep, **out}


def balanced(frame):
    frame["cost_Balanced"] = frame.mean_wait * frame.n + 5 * frame.idle_min + 5 * frame.overtime_min
    frame["cost_from_arrival"] = frame.mean_wait_from_arrival * frame.n + 5 * frame.idle_min + 5 * frame.overtime_min
    return frame


def session_boot(per_session_a, per_session_b, n_boot=2000, seed=1):
    """Paired difference b - a of per-session values, with a session bootstrap interval."""
    d = np.asarray(per_session_b, float) - np.asarray(per_session_a, float)
    draws = np.random.default_rng(seed).integers(0, len(d), (n_boot, len(d)))
    boot = d[draws].mean(axis=1)
    return d.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5)
