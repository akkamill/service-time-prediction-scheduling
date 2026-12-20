"""Shared set-up for Step 8. Builds on Step 7's helpers and changes no frozen choice."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "08_further_work"))
from common import *  # noqa: E402,F401,F403
from patterns import NEW, schedule  # noqa: E402,F401
from shared_shape import dome_profile  # noqa: E402,F401

HERE = Path(__file__).resolve().parent       # common.py brings in its own HERE
OUT = HERE / "results"
FIG = HERE / "figures"
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
DOME = "Model C: dome"
dome_scales = json.loads((ROOT / "08_further_work/results/option6_chosen_scales.json").read_text())
spec = json.loads((ROOT / "03_models/frozen_model_spec.json").read_text())
XGB = {**spec["xgboost_settings"], "tree_method": "hist", "n_jobs": 8, "random_state": 42}
near_equal = pd.read_csv(ROOT / "04_booking_window/tables/near_equal_settings.csv").reset_index(names="setting")


def visit_table():
    """Visits in time order with the frozen inputs, built as in Step 6."""
    data = pd.read_csv(ROOT / "data/processed/consultations.csv", keep_default_na=False, na_values=[""]).sort_values(["session", "position"]).reset_index(drop=True)
    visit = pd.DataFrame({
        "log_visit_no": np.log1p(data.visit_no.astype(float)), "first_visit": data.first_visit.astype(int), "episode_index": data.episode_index, "male": (data.gender == "M").astype(int),
        "main_cancer": data.main_cancer.astype(int), "secondary_cancer": data.secondary_cancer.astype(int), "afternoon": (data.am_pm == "afternoon").astype(int), "working_day": data.working_day.astype(int),
        **{f"addr_{a.replace(' ', '_')}": (data.address == a).astype(int) for a in ["In the city", "Out of city", "Out of province", "Unknown"]},
        **{f"day_{d}": (data.day_of_week == d).astype(int) for d in ["Tuesday", "Wednesday", "Friday", "Saturday"]}})
    target = data.serv_time_min.where(data.in_v3_measurement_aware)
    grouped = target.groupby(data.patient_id)
    history = pd.DataFrame({"hist_visits": data.groupby("patient_id").cumcount(), "hist_mean": grouped.transform(lambda s: s.shift().expanding().mean()),
                            "hist_last": grouped.transform(lambda s: s.shift().ffill()), "hist_sessions_since": data.session - data.groupby("patient_id").session.shift()})
    return data, pd.concat([visit, history, data[["session_size"]]], axis=1)[spec["inputs"]]


def queue_row(world, order, appointment, scenario, session, rep, predicted):
    """Runs one booked session and adds the fairness measures."""
    n = world.sessions[session]["n"]
    draw = world.draw(session, rep)
    first_visit = np.array([g[0] for g in world.sessions[session]["group"]], bool)
    mu, sd = SCENARIOS[scenario]
    service = draw["service"][order]
    arrival = appointment + mu + sd * draw["z"][order]
    start, end = run_queue(arrival, service)
    wait = np.full(n, np.nan)
    wait[order] = np.maximum(0, start - np.maximum(arrival, appointment))
    longest = np.argsort(predicted.pred_mean.to_numpy())[-max(1, n // 3):]
    return {"session": session, "rep": rep, **outcomes(appointment, arrival, start, end, service), "first_wait": wait[first_visit].mean() if first_visit.any() else np.nan,
            "other_wait": wait[~first_visit].mean() if (~first_visit).any() else np.nan, "long_wait": wait[longest].mean()}


def run_frozen(world, predictions, name, scenario, session, rep):
    """Any Step 6 schedule, or the Step 7 dome, with its chosen scale."""
    n = world.sessions[session]["n"]
    first_visit = np.array([g[0] for g in world.sessions[session]["group"]], bool)
    if name in NEW:
        order, appointment = schedule(name, dome_scales[name], predictions[session], first_visit)
    else:
        order, slots = plan(BY_NAME[name], scales[name], n, predictions[session], world.draw(session, rep)["service"])
        appointment = appointments(order, slots)
    return queue_row(world, order, appointment, scenario, session, rep, predictions[session])


def clear_counts(frame):
    """Counts settings by whether each difference's interval excludes zero."""
    rows = []
    for key, part in frame.groupby(["policy", "against", "metric"], sort=False):
        rows.append({"comparison": f"{key[0]} against {key[1]}", "metric": key[2], "settings": len(part), "clearly_better": int((part.ci_high < 0).sum()), "not_clear": int(((part.ci_low <= 0) & (part.ci_high >= 0)).sum()),
                     "clearly_worse": int((part.ci_low > 0).sum()), "lowest": part.difference.min(), "median": part.difference.median(), "highest": part.difference.max()})
    return pd.DataFrame(rows)
