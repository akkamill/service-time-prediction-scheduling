"""Option 3, second part: did the booking window drift over time?

No added explanation closed the idle gap, yet a 220-minute window fit 2019 far better. So we fit the window separately in each study quarter, with the calibrated
punctuality held fixed. Each quarter is too small for five session-size groups, so this uses the four overall targets. A diagnostic only: it chooses nothing.
"""
from common import *  # noqa: F403
from joblib import Parallel, delayed

REPS = 20
WINDOWS = list(range(160, 271, 10))
MU, SD = 15, 20
sessions = pd.read_csv(ROOT / "data/processed/sessions.csv").set_index("session")
world = World()
TARGETS = ["idle_gaps", "visible_idle", "no_gap", "span"]


def observed_values(part):
    return np.array([part.idle_gaps.mean(), part.idle_min.mean(), (part.idle_gaps == 0).mean(), part.span_of_starts_min.mean()])


def simulate(window, ids):
    rows = []
    for session in ids:
        n = world.sessions[session]["n"]
        appointment = booked_times(n, "fixed window", window)
        for rep in range(REPS):
            draw = world.draw(session, rep)
            start, end = run_queue(appointment + MU + SD * draw["z"], draw["service"])
            rows.append(measure_like_the_clinic(start, end, draw["delay"]))
    frame = pd.DataFrame(rows)
    return np.array([frame.idle_gaps.mean(), frame.visible_idle_min.mean(), (frame.idle_gaps == 0).mean(), frame.span_of_starts_min.mean()])


def quarter_row(quarter, part):
    ids = part.index.tolist()
    observed = observed_values(part)
    rng = np.random.default_rng(1)
    se = np.std([observed_values(part.iloc[rng.integers(0, len(part), len(part))]) for _ in range(600)], axis=0)
    fits = [(window, float(np.sqrt((((simulate(window, ids) - observed) / se) ** 2).mean()))) for window in WINDOWS]
    best = min(fits, key=lambda f: f[1])
    near = [w for w, d in fits if d <= best[1] + 0.25]
    return {"study_quarter": quarter, "sessions": len(ids), "patients_per_session": part.n_all.mean(), "observed_idle": observed[1], "observed_gaps": observed[0], "best_window": best[0], "distance": best[1], "near_low": min(near), "near_high": max(near),
            "distance_at_190": dict(fits)[190]}


rows = Parallel(n_jobs=JOBS)(delayed(quarter_row)(q, g) for q, g in sessions.groupby("study_quarter"))
result = pd.DataFrame(rows)
result.round(2).to_csv(OUT / "option3_window_by_quarter.csv", index=False, lineterminator="\n")
print(result.round(2).to_string(index=False))
