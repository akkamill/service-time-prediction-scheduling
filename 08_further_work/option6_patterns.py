"""Option 6: smarter booking patterns.

New schedules, all built on Model C's slots (and Model A's, for slot shapes):
  * Two at start: the first two patients share the first time, so the doctor is rarely left waiting at the start (Bailey and Welch).
  * Dome: shorter slots at the start and end, longer in the middle (Robinson and Chen). Total booked time is unchanged.
  * Short first, first visits stay: first visits keep their booked place, and other patients are ordered shortest first around them.
  * Half short first: order by the average of booked place and slot rank, so nobody moves as far.

Same method as Step 5: each schedule gets one slot scale, chosen on Q4 2018, averaged over the two baselines. Then 2019, once, with the four arrival patterns,
the duration-rule check and the fairness check that "short visits first" failed. Reported as exploratory, because 2019 has already been used for the final test.
"""
from common import *  # noqa: F403
from joblib import Parallel, delayed
from patterns import NEW, schedule

REPS = 40
OLD = [MODEL_A, MODEL_C, MODEL_C_SHORT]


def run_schedule(world, predictions, name, scale, scenario, session, rep):
    n = world.sessions[session]["n"]
    draw = world.draw(session, rep)
    first_visit = np.array([g[0] for g in world.sessions[session]["group"]], bool)
    mu, sd = SCENARIOS[scenario]
    if name in NEW:
        order, appointment = schedule(name, scale, predictions[session], first_visit)
    else:
        order, slots = plan(BY_NAME[name], scale, n, predictions[session], draw["service"])
        appointment = appointments(order, slots)
    service = draw["service"][order]
    arrival = appointment + mu + sd * draw["z"][order]
    start, end = run_queue(arrival, service)
    wait = np.full(n, np.nan)
    wait[order] = np.maximum(0, start - np.maximum(arrival, appointment))
    longest = np.argsort(predictions[session].pred_mean.to_numpy())[-max(1, n // 3):]
    return {"session": session, "rep": rep, **outcomes(appointment, arrival, start, end, service), "first_wait": wait[first_visit].mean() if first_visit.any() else np.nan,
            "other_wait": wait[~first_visit].mean() if (~first_visit).any() else np.nan, "long_wait": wait[longest].mean()}


# hand checks on the patterns, before any result counts
_check = pd.DataFrame({"pred_a": [10.0] * 6, "pred_mean": [20.0, 5.0, 12.0, 8.0, 30.0, 6.0]})
_first = np.array([False, False, True, False, False, False])
assert schedule("Model C: short first, first visits stay", 1.0, _check, _first)[0].tolist() == [1, 5, 2, 3, 0, 4]
assert schedule("Model C: half short first", 1.0, _check, _first)[0].tolist() == [1, 0, 2, 3, 5, 4]
_two = schedule("Model A: two at start", 1.0, _check, _first)[1]
assert _two[0] == _two[1] == 0 and np.all(np.diff(_two) >= 0) and _two[-1] <= 50
_dome = np.diff(schedule("Model A: dome", 1.0, _check, _first)[1])
assert _dome[0] < _dome[2] and abs(schedule("Model A: dome", 1.0, _check, _first)[1][-1] - 50) < 15


# ---------------------------------------------------------------- choose scales on Q4 2018
q4_ids, q4_predictions, q4_world, _ = load("q4")


def tune(name, scale, scenario):
    frame = add_costs(pd.DataFrame([run_schedule(q4_world, q4_predictions, name, scale, scenario, s, r) for s in q4_ids for r in range(REPS)]))
    return {"policy": name, "scale": scale, "scenario": scenario, "cost": frame.cost_Balanced.mean()}


grid = pd.DataFrame(Parallel(n_jobs=JOBS)(delayed(tune)(n, float(k), b) for n in NEW for k in SCALES for b in ["Calibrated: leaning late", "Staff-informed: early"]))
grid.round(3).to_csv(OUT / "option6_scale_grid.csv", index=False, lineterminator="\n")
average = grid.groupby(["policy", "scale"], sort=False).cost.mean().reset_index()
chosen = average.loc[average.groupby("policy", sort=False).cost.idxmin()].set_index("policy").scale.to_dict()
(OUT / "option6_chosen_scales.json").write_text(json.dumps(chosen, indent=2))
print(chosen, flush=True)
assert all(0.70 < v < 1.55 for v in chosen.values()), "a chosen scale sits at the edge of the range"

# ---------------------------------------------------------------- 2019, with both duration rules
ids, predictions, world, _ = load("2019")
recorded_world = load("2019", keep_recorded=True)[2]
WORLDS = {"Main rule": world, "Recorded durations": recorded_world}


def frame_for(name, scenario, rule):
    target = WORLDS[rule]
    rows = [run_schedule(target, predictions, name, chosen[name] if name in NEW else scales[name], scenario, s, r) for s in ids for r in range(REPS)]
    frame = add_costs(pd.DataFrame(rows))
    frame["policy"], frame["scenario"], frame["rule"] = name, scenario, rule
    return frame


frames = pd.concat(Parallel(n_jobs=JOBS)(delayed(frame_for)(n, s, r) for n in [*OLD, *NEW] for s in SCENARIOS for r in WORLDS))
frames.groupby(["rule", "scenario", "policy"], sort=False)[["mean_wait", "idle_min", "overtime_min", "cost_Balanced", "first_wait", "other_wait", "long_wait"]].mean().round(2).to_csv(OUT / "option6_summary.csv", lineterminator="\n")
rows = []
for (rule, scenario), part in frames.groupby(["rule", "scenario"], sort=False):
    for metric in ["cost_Balanced", "mean_wait", "first_wait"]:
        d = paired_interval(part, MODEL_A, metric)
        rows.append(d.assign(rule=rule, scenario=scenario))
differences = pd.concat(rows)
differences.round(2).to_csv(OUT / "option6_differences.csv", index=False, lineterminator="\n")
pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 300, "display.max_colwidth", 44)
print(pd.read_csv(OUT / "option6_summary.csv").to_string(index=False))
print(differences[differences.metric == "cost_Balanced"][["rule", "scenario", "policy", "difference", "ci_low", "ci_high"]].round(1).to_string(index=False))
