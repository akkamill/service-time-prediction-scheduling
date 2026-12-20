"""Step 5: fix every scheduling setting on Q4 2018, before 2019 is touched.

Design, fixed before any result was seen:
  * Sessions: Q4 2018 (50 sessions). Slots come from models fitted on Q1-Q3, the same way 2019 slots will come from models fitted on 2018.
  * Each policy gets one slot scale, chosen to minimise the balanced cost averaged over the two baselines (Step 4).
    A clinic does not know which baseline is true, so the scale must not depend on it.
  * Balanced cost per session: total patient waiting + 5 x idle + 5 x overtime. These weights come from the range in Feng et al. (2024).
  * Results here are for choosing settings. The final answer comes from 2019 in Step 7.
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
sys.path.insert(0, str(HERE.parent / "simulation"))
from policies import BASELINES, POLICIES, SCALES, SCENARIOS, add_costs, group_levels, paired_interval, run_policy, run_source, ServiceSources  # noqa: E402
from sim_core import World  # noqa: E402

TAB = HERE / "tables"
TAB.mkdir(exist_ok=True)
REPS, JOBS = 40, 18

rolling = pd.read_csv(HERE.parent / "03_models/rolling_predictions_2018.csv")
q4 = rolling[rolling.rolling_block == 4]
ids = sorted(q4.session.unique().tolist())
assert len(ids) == 50
predictions = {s: g.sort_values("position") for s, g in q4.groupby("session")}
world = World(sessions=ids)
for s in ids:
    assert len(predictions[s]) == world.sessions[s]["n"] and (predictions[s].record_id.to_numpy() == world.sessions[s]["record_id"]).all()


def run_setting(policy, scale, scenario):
    frame = add_costs(pd.DataFrame([run_policy(world, predictions, policy, scale, scenario, s, r) for s in ids for r in range(REPS)]))
    return {"policy": policy["name"], "scale": scale, "scenario": scenario, "mean_wait": frame.mean_wait.mean(), "idle_min": frame.idle_min.mean(),
            "overtime_min": frame.overtime_min.mean(), "booked_min": frame.booked_min.mean(), "cost": frame.cost_Balanced.mean()}


jobs = [(p, float(k), b) for p in POLICIES for k in (SCALES if p["tuned"] else [1.0]) for b in BASELINES]
print("settings:", len(jobs), flush=True)
grid = pd.DataFrame(Parallel(n_jobs=JOBS)(delayed(run_setting)(*j) for j in jobs))
grid.round(3).to_csv(TAB / "scale_grid.csv", index=False, lineterminator="\n")

average = grid.groupby(["policy", "scale"], sort=False).cost.mean().reset_index()
chosen = average.loc[average.groupby("policy", sort=False).cost.idxmin()].set_index("policy")
chosen_scales = chosen.scale.to_dict()
(HERE / "chosen_scales.json").write_text(json.dumps(chosen_scales, indent=2))
print(chosen.round(2).to_string(), flush=True)


def run_chosen(policy, scenario):
    frame = add_costs(pd.DataFrame([run_policy(world, predictions, policy, chosen_scales[policy["name"]], scenario, s, r) for s in ids for r in range(REPS)]))
    frame["policy"], frame["scenario"] = policy["name"], scenario
    return frame


frames = pd.concat(Parallel(n_jobs=JOBS)(delayed(run_chosen)(p, s) for p in POLICIES for s in SCENARIOS))
summary = frames.groupby(["scenario", "policy"], sort=False)[["booked_min", "mean_wait", "p90_wait", "idle_min", "overtime_min", "average_queue", "utilisation_pct", "cost_Balanced"]].mean()
summary.round(2).to_csv(TAB / "q4_policy_summary.csv", lineterminator="\n")
pd.set_option("display.width", 200, "display.max_columns", 30, "display.max_rows", 80, "display.max_colwidth", 42)
print(summary.round(1).to_string(), flush=True)
differences = pd.concat([paired_interval(frames[frames.scenario == sc], POLICIES[0]["name"], "cost_Balanced").assign(scenario=sc) for sc in SCENARIOS])
differences.round(2).to_csv(TAB / "q4_cost_against_current.csv", index=False, lineterminator="\n")

# Check the service-source code on Q2-Q3 pools. RQ2 itself is answered on 2019.
sources = ServiceSources(world, rolling, [2, 3])
levels = group_levels(q4.sort_values(["session", "position"]))
rows = []
for name in ["Replay: real durations", "Model A: one distribution", "Model B: group distributions", "Model C: prediction with noise"]:
    frame = pd.DataFrame([run_source(sources, name, s, r, predictions[s], levels[s], 190, 15, 20) for s in ids for r in range(10)])
    rows.append({"source": name, "gaps": frame.idle_gaps.mean(), "visible_idle": frame.visible_idle_min.mean(), "span": frame.span_of_starts_min.mean(), "sd_span": frame.groupby("session").span_of_starts_min.mean().std(), "wait": frame.mean_wait.mean()})
print(pd.DataFrame(rows).round(2).to_string(index=False))
