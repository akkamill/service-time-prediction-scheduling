"""Hand-checked tests for the queue model. Run: python test_sim_core.py"""
import numpy as np

from sim_core import booked_times, measure_like_the_clinic, outcomes, run_day, run_queue


def same(a, b):
    assert np.allclose(np.asarray(a, float), np.asarray(b, float)), (a, b)


# 1. Three punctual patients, worked by hand.
start, end = run_queue(np.array([0.0, 10.0, 20.0]), np.array([15.0, 5.0, 4.0]), doctor_start=0)
same(start, [0, 15, 20])
same(end, [15, 20, 24])

# 2. The doctor starts late, so the first patient waits for them.
start, _ = run_queue(np.array([0.0]), np.array([5.0]), doctor_start=2)
same(start, [2])

# 3. A late patient does not block the next one.
start, _ = run_queue(np.array([0.0, 30.0, 12.0]), np.array([10.0, 5.0, 5.0]), doctor_start=0)
same(start, [0, 30, 12])

# 4. Two patients waiting: the earlier appointment goes first, whoever arrived first.
start, _ = run_queue(np.array([0.0, 6.0, 5.0]), np.array([10.0, 5.0, 5.0]), doctor_start=0)
same(start, [0, 10, 15])

# 5. An early patient is seen as soon as the doctor is free, before their appointment.
start, _ = run_queue(np.array([0.0, 2.0]), np.array([5.0, 5.0]), doctor_start=0)
same(start, [0, 5])

# 6. Patients arriving before opening wait for the doctor.
start, _ = run_queue(np.array([-10.0, -5.0]), np.array([5.0, 5.0]), doctor_start=2)
same(start, [2, 7])

# 7. Random punctual sessions match the Lindley recursion.
rng = np.random.default_rng(1)
for _ in range(200):
    n = rng.integers(2, 30)
    appointment = np.arange(n) * rng.uniform(5, 20)
    service = rng.lognormal(2.4, 0.4, n)
    start, end = run_queue(appointment, service, doctor_start=0)
    expected = np.zeros(n)
    for i in range(1, n):
        expected[i] = max(appointment[i], expected[i - 1] + service[i - 1])
    same(start, expected)
    assert (start[1:] >= end[:-1] - 1e-9).all()     # never two patients at once

# 8. Measures for test 1. Waits are 0, 5 and 0; the doctor is never idle; 24 minutes of work.
appointment = np.array([0.0, 10.0, 20.0])
result = outcomes(appointment, appointment, np.array([0.0, 15.0, 20.0]), np.array([15.0, 20.0, 24.0]), np.array([15.0, 5.0, 4.0]), doctor_start=0, closing=20.0)
same([result["mean_wait"], result["idle_min"], result["overtime_min"], result["end_min"]], [5 / 3, 0, 4, 24])
same(result["average_queue"], 5 / 24)      # one patient queues for 5 of 24 minutes

# 9. Idle time: the doctor waits 10 minutes for the second patient.
result = outcomes(np.array([0.0, 20.0]), np.array([0.0, 20.0]), np.array([0.0, 20.0]), np.array([10.0, 25.0]), np.array([10.0, 5.0]), doctor_start=0)
same(result["idle_min"], 10)

# 10. The clinic's instrument. Consult ends at 10, next starts at 20, payment at 14: visible idle is 6, not 10.
seen = measure_like_the_clinic(np.array([0.0, 20.0]), np.array([10.0, 25.0]), np.array([4.0, 4.0]))
same([seen["idle_gaps"], seen["visible_idle_min"], seen["span_of_starts_min"]], [1, 6, 20])
# Payment comes after the next start, so the gap stays hidden.
seen = measure_like_the_clinic(np.array([0.0, 11.0]), np.array([10.0, 25.0]), np.array([4.0, 4.0]))
same([seen["idle_gaps"], seen["visible_idle_min"]], [0, 0])

# 11. Full day: the morning ends by 50, so lunch starts then and the afternoon opens on time at 100.
a_start, a_end, p_start, p_end, restart = run_day(np.array([0.0, 10.0]), np.array([25.0, 25.0]), np.array([100.0]), np.array([10.0]), 100, 30, doctor_start=0)
same(a_end, [25, 50])
same(p_start, [100])
same(restart, 100)

# 12. Full day: the morning overruns to 90 and lunch lasts 30, so the afternoon starts at 120, not 100.
a_start, a_end, p_start, p_end, restart = run_day(np.array([0.0]), np.array([90.0]), np.array([100.0, 101.0]), np.array([10.0, 10.0]), 100, 30, doctor_start=0)
same(p_start, [120, 130])
same(restart, 120)

# 13. Full day: an early afternoon patient cannot jump in before lunch ends.
a_start, a_end, p_start, p_end, restart = run_day(np.array([0.0]), np.array([95.0]), np.array([90.0]), np.array([10.0]), 100, 30, doctor_start=0)
same(p_start, [125])

# 13b. A gap in the morning list must not let an early afternoon patient in. The second morning patient
# arrives at 80 and the afternoon patient at 60. The afternoon patient still waits for the morning and lunch.
a_start, a_end, p_start, p_end, restart = run_day(np.array([0.0, 80.0]), np.array([10.0, 10.0]), np.array([60.0]), np.array([10.0]), 100, 30, doctor_start=0)
same(a_start, [0, 80])
same(p_start, [120])

# 13c. Afternoon patients waiting at reopening are seen in booked order, whoever arrived first.
a_start, a_end, p_start, p_end, restart = run_day(np.array([0.0]), np.array([95.0]), np.array([92.0, 90.0]), np.array([10.0, 10.0]), 100, 30, doctor_start=0)
same(p_start, [125, 135])

# 13d. Morning results do not depend on the lunch settings.
rng = np.random.default_rng(3)
for _ in range(100):
    am, pm = np.sort(rng.uniform(0, 200, 15)), np.sort(rng.uniform(0, 200, 15))
    service_am, service_pm = rng.lognormal(2.4, 0.4, 15), rng.lognormal(2.4, 0.4, 15)
    first = run_day(am, service_am, pm + 240, service_pm, 240, 30, doctor_start=0)
    second = run_day(am, service_am, pm + 360, service_pm, 360, 60, doctor_start=0)
    same(first[0], second[0])
    same(first[1], second[1])

# 14. Booking families.
same(booked_times(4, "fixed window", 200), [0, 50, 100, 150])
same(booked_times(4, "fixed slot", 15), [0, 15, 30, 45])
same(booked_times(4, "workload window", (100, 25)), [0, 50, 100, 150])
same(booked_times(16, "published template", None)[:2], [0, 15])
same(booked_times(24, "published template", None)[1], 10)

print("All tests passed.")
