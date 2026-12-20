#!/bin/bash
# Re-runs every analysis used in the paper, from data/raw to the figures.
# Usage: PYTHON=path/to/python bash run_paper.sh
set -e
cd "$(dirname "$0")"
ROOT="$PWD"
PYTHON="${PYTHON:-python3}"

step() {
    local folder="$1"; shift
    cd "$ROOT/$folder"
    for script in "$@"; do
        echo "--- $folder/$script"
        $PYTHON "$script" > /dev/null
    done
}

step 01_preprocessing preprocess.py verify_outputs.py filter_evidence.py
step 02_measurement measurement.py
step 03_models models.py
step simulation test_sim_core.py
step 04_booking_window booking_window.py
step 05_scheduling choose_settings.py
step 07_final_test final_models.py final_simulation.py
step 08_further_work option6_patterns.py option3_window_drift.py
step 09_practical_checks item5_tune_shape.py item1_one_at_a_time.py item7_explain_model.py
step 10_paper_strategies 01_new_predictions.py 02_choice_of_k.py 04_rq3_new_policies.py 04b_widen_shape_search.py
step 11_paper_results 01_prediction_accuracy.py 02_equal_booked_time.py 03_checks.py 05_booked_time_sweep.py 04_figures.py
echo "finished"
