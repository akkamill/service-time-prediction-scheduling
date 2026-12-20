"""The new booking patterns of Option 6, shared by its two scripts."""
import numpy as np

NEW = {
    "Model A: two at start": {"column": "pred_a", "shape": "two"},
    "Model C: two at start": {"column": "pred_mean", "shape": "two"},
    "Model A: dome": {"column": "pred_a", "shape": "dome"},
    "Model C: dome": {"column": "pred_mean", "shape": "dome"},
    "Model C: short first, first visits stay": {"column": "pred_mean", "order": "protect"},
    "Model C: half short first": {"column": "pred_mean", "order": "half"},
}

def schedule(name, scale, predicted, first_visit):
    """Returns the booked order and appointment times, in booked order."""
    spec = NEW[name]
    n = len(predicted)
    slots = predicted[spec["column"]].to_numpy(float) * scale
    rank = np.argsort(np.argsort(slots, kind="stable"), kind="stable")
    order = np.arange(n)
    if spec.get("order") == "protect":
        movable = np.flatnonzero(~first_visit)
        order = order.copy()
        order[movable] = movable[np.argsort(slots[movable], kind="stable")]
    elif spec.get("order") == "half":
        order = np.argsort(np.arange(n) + rank, kind="stable")
    shaped = slots[order].copy()
    if spec.get("shape") == "dome":
        place = (np.arange(n) + 0.5) / n
        shaped *= 0.85 + 0.45 * np.sin(np.pi * place) ** 2
        shaped *= slots.sum() / shaped.sum()
    appointment = np.concatenate([[0.0], np.cumsum(shaped)[:-1]])
    if spec.get("shape") == "two" and n > 2:     # the second patient joins the first, and the time saved is spread over the rest
        appointment = appointment.copy()
        saving = appointment[1]
        appointment[1:] -= saving * (1 - np.arange(n - 1) / (n - 1))
    return order, appointment
