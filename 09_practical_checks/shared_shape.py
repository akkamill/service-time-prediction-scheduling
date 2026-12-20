"""The slot-shape curve alone, so charts can draw it without loading the simulation."""
import numpy as np


def dome_profile(place, edge=0.85, peak=1.30, centre=0.5):
    """Slot multiplier at a place from 0 to 1 in the session. It averages 1, so total booked time stays the same."""
    place = np.clip(place, 0, 1)
    power = np.log(0.5) / np.log(centre)
    grid = (np.arange(1000) + 0.5) / 1000
    curve = lambda x: edge + (peak - edge) * np.sin(np.pi * x ** power) ** 2
    return curve(place) / curve(grid).mean()
