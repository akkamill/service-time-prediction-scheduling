# The Impact of Service Time Prediction on Outpatient Appointment Scheduling under Uncertain Patient Arrivals

Code, data and saved results for the paper of the same title (manuscript in preparation).

The study compares four service-time prediction models: homogeneous (Model A), rule-based, cluster-based (Model B) and individual XGBoost (Model C). Each model sets appointment slot lengths in a discrete-event simulation (SimPy) of a single-physician outpatient clinic. The strategies are evaluated under four hypothetical patient arrival scenarios, using the publicly available Hangu dataset (2018 for development, 2019 for evaluation).

This repository contains only the code and results that the paper uses.

## Where each part of the paper comes from

| Paper section | What | Script(s) |
|---|---|---|
| 2.1 Dataset and preprocessing | Raw files, one row per visit and per session, filter flags | `01_preprocessing/get_raw_data.py`, `preprocess.py`, `verify_outputs.py` |
| 2.1 | Records after a record shorter than 3 min (+4.5 min) | `01_preprocessing/filter_evidence.py` |
| 2.1 | Payment delays by record type (+5.1 and +3.6 min) | `02_measurement/measurement.py` |
| 2.2 Prediction models | Hyperparameter tuning, rolling-origin predictions, choice of K | `03_models/models.py` |
| 2.2 | Final models trained on 2018, predictions for 2019 | `07_final_test/final_models.py` |
| 2.2 | Rule-based models, Model B (K = 3, 4), both XGBoost variants | `10_paper_strategies/01_new_predictions.py` |
| 2.2 | Elbow and silhouette criteria | `10_paper_strategies/02_choice_of_k.py` |
| 2.3 DES model | Simulation engine and scheduling policies | `simulation/sim_core.py`, `simulation/policies.py` |
| 2.3 | Verification: hand-calculated cases, Lindley recursion | `simulation/test_sim_core.py` |
| 2.3 | Calibration (2,898 settings, distance D, 103 near-equal settings) | `04_booking_window/booking_window.py` |
| 2.3 / 3.2 | Validation on 2019 without recalibration | `07_final_test/final_simulation.py` |
| 3.2 | Quarterly recalibration (window drift in 2019) | `08_further_work/option3_window_drift.py` |
| 2.5 Strategies | Scale factors of the plain strategies | `05_scheduling/choose_settings.py`, `08_further_work/option6_patterns.py` |
| 2.5 | Tuned appointment slot profiles | `09_practical_checks/item5_tune_shape.py`, `10_paper_strategies/04_rq3_new_policies.py`, `04b_widen_shape_search.py` |
| 2.5 / 3.6 | Session size estimated from previous sessions | `09_practical_checks/item1_one_at_a_time.py` |
| 3.1 | Permutation feature importance | `09_practical_checks/item7_explain_model.py` |
| 3.1, Table 5 | MAE, RMSE, R² of all models | `11_paper_results/01_prediction_accuracy.py` |
| 3.3–3.4, Table 6 | Main experiment, equal total scheduled time, 103 settings, Monte Carlo error | `11_paper_results/02_equal_booked_time.py` |
| 2.3, 3.6, Table 7 | M/M/1 verification, sensitivity analyses | `11_paper_results/03_checks.py` |
| 3.5 | Cost against total scheduled time | `11_paper_results/05_booked_time_sweep.py` |
| Figures 5–7 | Figures | `11_paper_results/04_figures.py` |

Shared helpers: `08_further_work/common.py`, `08_further_work/patterns.py`, `09_practical_checks/shared.py`, `09_practical_checks/shared_shape.py`, `10_paper_strategies/common6.py` and `11_paper_results/rev_common.py`.

Figures 1–4 of the paper (method diagrams, arrival densities and slot profiles) were drawn separately and are not produced by this code.

Each script writes its output next to itself, in `tables/`, `results/` or `figures/`. Those folders hold the results reported in the paper, so you can check the numbers without re-running anything.

## Re-running

Use Python 3.12 with the exact package versions in `requirements.txt`:

```
pip install -r requirements.txt
PYTHON=python bash run_paper.sh
```

The scripts run in parallel with up to 18 workers (`JOBS` in `04_booking_window/booking_window.py` and `05_scheduling/choose_settings.py`). The full run takes several hours, and most of that time is the calibration grid. Results are deterministic (fixed seeds and common random numbers).

The 2019 data were used once for the planned evaluation, on models and settings fixed using 2018 data. The analyses added afterwards are reported as exploratory in the paper (Section 2.5).

## Data

| Path | Contents |
|---|---|
| `data/raw/` | Original files of the Hangu dataset at a pinned commit of the data authors' repository, with their licence and citation file |
| `data/processed/consultations.csv` | One row per visit (6,853), produced by `01_preprocessing/preprocess.py` |
| `data/processed/sessions.csv` | One row per session (381) |
| `data/DATA_DICTIONARY.md` | Meaning of every column |

Source: Feng, H., Jia, Y., Zhou, S., Chen, H., & Huang, T. (2023). A Dataset of Service Time and Related Patient Characteristics from an Outpatient Clinic. *Data*, 8(3), 47. https://doi.org/10.3390/data8030047

## Licence

- **Code:** MIT licence (`LICENSE`).
- **Data:** the files in `data/raw/` and the derived files in `data/processed/` are licensed under CC BY-NC-SA 4.0 by the data authors (`data/raw/LICENSE`). They may be used for non-commercial purposes with credit to the data authors, and derived data must be shared under the same licence.
