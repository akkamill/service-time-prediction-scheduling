"""Shared set-up for Step 7 (further work). Nothing here changes a frozen choice from Steps 1 to 6."""
import os
for var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[var] = "1"
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "simulation"))
OUT = HERE / "results"
FIG = HERE / "figures"
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
JOBS = 18

from policies import COSTS, POLICIES, SCALES, SCENARIOS, add_costs, appointments, group_levels, paired_interval, plan, run_full_day, run_policy  # noqa: E402,F401
from sim_core import DOCTOR_START, SESSION_MINUTES, World, booked_times, measure_like_the_clinic, outcomes, run_queue  # noqa: E402,F401

scales = json.loads((ROOT / "05_scheduling/chosen_scales.json").read_text())
BY_NAME = {p["name"]: p for p in POLICIES}
CURRENT, TUNED, MODEL_A, MODEL_B, MODEL_C = (POLICIES[i]["name"] for i in range(5))
MODEL_C60, MODEL_B_SHORT, MODEL_C_SHORT, PERFECT = (POLICIES[i]["name"] for i in range(5, 9))
BINS, BIN_NAMES = [0, 12, 15, 18, 21, 40], ["up to 12", "13-15", "16-18", "19-21", "22+"]


def load(period, keep_recorded=False):
    """period: '2019' (reserved sessions, frozen predictions) or 'q4' (Q4 2018, predictions from models fitted on Q1-Q3)."""
    if period == "2019":
        table = pd.read_csv(ROOT / "07_final_test/results/predictions.csv")
    else:
        rolling = pd.read_csv(ROOT / "03_models/rolling_predictions_2018.csv")
        table = rolling[rolling.rolling_block == 4].copy()
    ids = sorted(table.session.unique().tolist())
    predictions = {s: g.sort_values("position") for s, g in table.groupby("session")}
    world = World(sessions=ids, keep_recorded=keep_recorded)
    for s in ids:
        assert (predictions[s].record_id.to_numpy() == world.sessions[s]["record_id"]).all()
    return ids, predictions, world, table


def target_values(frame, gaps, idle, span, sizes):
    """The 14 calibration targets from Step 4."""
    values = {"idle gaps per session": frame[gaps].mean(), "visible idle minutes": frame[idle].mean(), "share with no gap": (frame[gaps] == 0).mean(), "span of starts": frame[span].mean()}
    grouped = frame.groupby(sizes, observed=True)
    for name in BIN_NAMES:
        part = grouped.get_group(name)
        values[f"idle, {name}"] = part[idle].mean()
        values[f"span, {name}"] = part[span].mean()
    return pd.Series(values)


def session_targets(ids):
    """Observed targets and their bootstrap standard errors, for a list of sessions."""
    sessions = pd.read_csv(ROOT / "data/processed/sessions.csv").set_index("session")
    sessions["size_bin"] = pd.cut(sessions.n_all, BINS, labels=BIN_NAMES)
    part = sessions.loc[ids]
    observed = target_values(part, "idle_gaps", "idle_min", "span_of_starts_min", "size_bin")
    rng = np.random.default_rng(1)
    se = pd.DataFrame([target_values(part.iloc[rng.integers(0, len(part), len(part))], "idle_gaps", "idle_min", "span_of_starts_min", "size_bin") for _ in range(600)]).std()
    return sessions, observed, se


def boot_mean(values, n_boot=2000, seed=1):
    """Mean of per-unit values and its 95% interval, resampling the units."""
    values = np.asarray(values, float)
    draws = np.random.default_rng(seed).integers(0, len(values), (n_boot, len(values)))
    boot = values[draws].mean(axis=1)
    return values.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5)
