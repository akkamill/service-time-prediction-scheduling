"""Shared set-up for the final paper analyses (equal total scheduled time, checks, sweep and figures).

Reuses the project's simulation (simulation/), the Step 8 helpers and the '10_paper_strategies' helpers. Nothing outside this
folder is changed. Every 2019 result here is exploratory: the single planned 2019 run was made on 2 November 2026.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "10_paper_strategies"))
from common6 import *  # noqa: E402,F401,F403  (numpy as np, pandas as pd, World, simulate, balanced, dome_profile, near_equal, SCENARIOS, paired_interval ...)

# common6 brings its own HERE, ROOT, OUT and FIG (the '10_paper_strategies' folder), so set ours again after the import.
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PW = ROOT / "10_paper_strategies" / "results"
OUT = HERE / "results"
FIG = HERE / "figures"
assert OUT.parent.name == "Revision_2026-12-13"
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
JOBS = 18
TARGET_240 = 240.0

SHORT = {"Calibrated: leaning late": "Late", "Staff-informed: early": "Early", "On time": "On time", "On time but very variable": "Very variable"}
SCEN_ORDER = list(SCENARIOS)

_chosen = json.loads((PW / "rq3_chosen_shapes.json").read_text())
_shape = lambda name: tuple(_chosen["shapes"][name][k] for k in ("edge", "peak", "centre"))
_shape_scale = lambda name: _chosen["shapes"][name]["scale"]
_plain = _chosen["plain_scales"]

# name: (prediction column, scale used in the paper's design, profile (edge, peak, centre) or None)
# Model C (absolute-error) has no scale chosen in the paper; it is chosen on 2018 Q4 in 02_equal_booked_time.py, the same way.
STRATEGIES = {
    "Model A": ("pred_a", _plain["Model A: one slot length"], None),
    "First visit": ("pred_fv", _plain["First visit only: group slots"], None),
    "First visit × cancer": ("pred_rule", _plain["First visit x cancer: group slots"], None),
    "Model B (K=3)": ("pred_b3", _plain["Model B, K=3: group slots"], None),
    "Model B (K=4)": ("pred_b", _plain["Model B, K=4: group slots"], None),
    "Model C (absolute-error)": ("pred_c", None, None),
    "Model C (squared-error)": ("pred_mean", _plain["Model C: individual slots"], None),
    "Model A, tuned shape": ("pred_a", _shape_scale("Model A: tuned shape"), _shape("Model A: tuned shape")),
    "First visit × cancer, tuned shape": ("pred_rule", _shape_scale("First visit x cancer: tuned shape"), _shape("First visit x cancer: tuned shape")),
    "Model C, tuned shape": ("pred_mean", TUNED_SHAPE["scale"], SHAPE),
    "Perfect information": ("actual", None, None),
}
assert STRATEGIES["Model C, tuned shape"][2] == _shape("Model C: tuned shape (same search)")
REFERENCE = "Model A"

test = pd.read_csv(PW / "predictions_2019_extended.csv")
IDS = sorted(test.session.unique())
PRED = {s: g.sort_values("position").reset_index(drop=True) for s, g in test.groupby("session")}
WORLD = World(sessions=IDS)


def relative_slots(pred, column, shape, actual=None):
    """Slot lengths before any scale: prediction x profile. Their ratios are the strategy's relative allocation."""
    values = actual if column == "actual" else pred[column].to_numpy(float)
    values = np.asarray(values, float)
    if shape is None:
        return values.copy()
    n = len(values)
    return values * dome_profile((np.arange(n) + 0.5) / n, *shape)


def slots_for(design, name, session, rep, world=WORLD, pred_map=PRED, scales=None):
    """design: 'paper' (the strategy's own tuned scale), 'equal240' (every session books 240 min),
    'equalA' (every session books what Model A books in the paper's design: 1.05 x 2018 median x n)."""
    column, scale, shape = STRATEGIES[name]
    pred = pred_map[session]
    actual = world.draw(session, rep)["service"] if column == "actual" else None
    raw = relative_slots(pred, column, shape, actual)
    if design == "paper":
        scale = (scales or {}).get(name, scale)
        return raw * scale
    if design == "equal240":
        target = TARGET_240
    elif design == "equalA":
        target = float(pred_map[session].pred_a.sum() * STRATEGIES["Model A"][1])
    else:
        raise ValueError(design)
    return raw * target / raw.sum()


def run_block(design, name, scenario, mu, sd, reps, scales=None, world=WORLD, pred_map=PRED, sessions=None):
    rows = []
    for s in (sessions or IDS):
        for r in range(reps):
            rows.append(simulate(world, s, r, slots_for(design, name, s, r, world, pred_map, scales), mu, sd))
    f = balanced(pd.DataFrame(rows))
    return f.assign(design=design, policy=name, scenario=scenario)


METRICS = {"cost_Balanced": "Balanced cost (min/session)", "mean_wait": "Waiting time (min/patient)", "idle_min": "Idle time (min/session)",
           "overtime_min": "Overtime (min/session)"}


# ---------------------------------------------------------------- lazily built worlds, so parallel workers build them once
_cache = {}


def q4_2018():
    """2018 Q4 sessions with predictions from models fitted on Q1-Q3 (the scale-tuning set of Step 5)."""
    if "q4" not in _cache:
        roll = pd.read_csv(PW / "rolling_predictions_2018_extended.csv")
        q4 = roll[roll.rolling_block == 4]
        ids = sorted(q4.session.unique())
        _cache["q4"] = (World(sessions=ids), {s: g.sort_values("position").reset_index(drop=True) for s, g in q4.groupby("session")}, ids)
    return _cache["q4"]


def q4_job(name, scale, scenario, reps=40):
    world, pred, ids = q4_2018()
    mu, sd = SCENARIOS[scenario]
    f = run_block("paper", name, scenario, mu, sd, reps, scales={name: scale}, world=world, pred_map=pred, sessions=ids)
    return {"policy": name, "scale": scale, "scenario": scenario, "cost": f.cost_Balanced.mean(), "mean_wait": f.mean_wait.mean(),
            "idle_min": f.idle_min.mean(), "overtime_min": f.overtime_min.mean(), "booked_min": f.booked_min.mean()}


def released_only():
    """Sensitivity for comment C55: simulate only the 6,637 visits of the authors' released file (drop the 216 removed visits)."""
    if "released" not in _cache:
        data = pd.read_csv(ROOT / "data/processed/consultations.csv", keep_default_na=False, na_values=[""]).sort_values(["session", "position"])
        keep_ids = set(data.loc[data.author_kept, "record_id"])
        world = World(sessions=IDS)
        pred = {}
        for s in IDS:
            info = world.sessions[s]
            mask = np.array([r in keep_ids for r in info["record_id"]])
            for key in ["recorded", "use_recorded", "record_id"]:
                info[key] = info[key][mask]
            info["group"] = [g for g, m in zip(info["group"], mask) if m]
            info["n"] = int(mask.sum())
            p = PRED[s]
            pred[s] = p[p.record_id.isin(keep_ids)].reset_index(drop=True)
            assert len(pred[s]) == info["n"] and (pred[s].record_id.to_numpy() == info["record_id"]).all()
        _cache["released"] = (world, pred)
    return _cache["released"]


def released_job(design, name, scenario, reps, scales):
    world, pred = released_only()
    mu, sd = SCENARIOS[scenario]
    return run_block(design, name, scenario, mu, sd, reps, scales=scales, world=world, pred_map=pred).assign(world="released file only (6,637 visits)")


def setting_job(design, setting_row, reps, scales, names):
    """All strategies in one of the 103 near-equal calibration settings; returns paired differences against Model A."""
    mu, sd = float(setting_row["mu"]), float(setting_row["sd"])
    part = pd.concat([run_block(design, n, f"setting {setting_row['setting']}", mu, sd, reps, scales=scales) for n in names])
    out = []
    for metric in METRICS:
        d = paired_interval(part, REFERENCE, metric, n_boot=1000)
        for r in d[d.policy != REFERENCE].itertuples(index=False):
            out.append({"design": design, "setting": int(setting_row["setting"]), "mu": mu, "sd": sd, "policy": r.policy, "against": REFERENCE,
                        "metric": metric, "difference": r.difference, "ci_low": r.ci_low, "ci_high": r.ci_high})
    means = part.groupby("policy")[list(METRICS) + ["booked_min"]].mean().reset_index().assign(design=design, setting=int(setting_row["setting"]))
    return out, means


def recorded_world():
    """Step 2 sensitivity rule: keep any recorded duration of at least 3 minutes (payment delay included)."""
    if "recorded" not in _cache:
        _cache["recorded"] = World(sessions=IDS, keep_recorded=True)
    return _cache["recorded"]


def variant_job(variant, design, name, scenario, reps, scales):
    """One strategy under one changed assumption. variant: 'no early start', 'recorded durations' or 'released file only'."""
    mu, sd = SCENARIOS[scenario]
    world, pred = WORLD, PRED
    if variant == "recorded durations":
        world = recorded_world()
    elif variant == "released file only":
        world, pred = released_only()
    rows = []
    for s in IDS:
        for r in range(reps):
            slots = slots_for(design, name, s, r, world, pred, scales)
            rows.append(simulate(world, s, r, slots, mu, sd, no_early_start=(variant == "no early start")))
    return balanced(pd.DataFrame(rows)).assign(design=design, policy=name, scenario=scenario, variant=variant)


def mm1_rep(rep, lam=1 / 15, mu=1 / 10, n=10_000, warm=1_000):
    """Verification: an M/M/1 queue through the same run_queue engine. Returns time-average and customer-average measures."""
    from sim_core import run_queue
    rng = np.random.default_rng([2026, rep])
    arrival = np.cumsum(rng.exponential(1 / lam, n))
    service = rng.exponential(1 / mu, n)
    start, end = run_queue(arrival, service, doctor_start=0.0)
    keep = slice(warm, n)
    wq = (start - arrival)[keep].mean()
    w = (end - arrival)[keep].mean()
    t0, t1 = arrival[warm], end[keep].max()
    busy = np.clip(np.minimum(end, t1) - np.maximum(start, t0), 0, None).sum()
    # time-average queue length (waiting, not in service) between t0 and t1
    times = np.concatenate([arrival, start]); change = np.concatenate([np.ones(n), -np.ones(n)])
    order = np.lexsort((change, times)); times, level = times[order], np.cumsum(change[order])
    inside = np.clip(times, t0, t1)
    lq = float((level[:-1] * np.diff(inside)).sum() / (t1 - t0))
    return {"rep": rep, "Wq": wq, "W": w, "Lq": lq, "utilisation": busy / (t1 - t0)}


def sweep_job(name, k, scenario, reps=40):
    """Every session books k x (2018 median) x n minutes, whatever the strategy; slots keep the strategy's relative allocation."""
    mu, sd = SCENARIOS[scenario]
    rows = []
    for s in IDS:
        target = k * float(PRED[s].pred_a.iloc[0]) * len(PRED[s])
        for r in range(reps):
            column, _, shape = STRATEGIES[name]
            raw = relative_slots(PRED[s], column, shape, WORLD.draw(s, r)["service"] if column == "actual" else None)
            rows.append(simulate(WORLD, s, r, raw * target / raw.sum(), mu, sd))
    f = balanced(pd.DataFrame(rows))
    return f.groupby("session")[["booked_min", "mean_wait", "idle_min", "overtime_min", "cost_Balanced", "n"]].mean().reset_index().assign(policy=name, k=k, scenario=scenario)
