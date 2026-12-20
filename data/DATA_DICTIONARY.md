# Data dictionary

Both files are built by `01_preprocessing/preprocess.py`. Times are seconds since midnight unless the name says otherwise, and a blank cell means the value is missing or does not apply.

When reading `address` in pandas, use `keep_default_na=False, na_values=[""]`, as in `verify_outputs.py`.

## consultations.csv

One row per visit: 6,853 rows, 48 columns.

### Identity and position

| Column | Meaning |
|---|---|
| `record_id` | Row number in `Raw_1.csv`, starting at 1 |
| `patient_id` | Anonymous patient ID |
| `session` | Half-day session, 1–381, in time order |
| `position` | Order in the session on the full list, starting at 1 |
| `session_size` | All visits in the session |
| `session_size_kept` | Visits in the session that are in the released file |
| `is_true_last` | Last visit of the session on the full list |

### Split

| Column | Meaning |
|---|---|
| `split` | `train` (2018) or `test` (2019) |
| `inner_split` | `fit` (2018 Q1–Q3), `val` (2018 Q4), blank for 2019 sessions |
| `rolling_block` | Quarter 1–4 of 2018 for rolling folds, blank in test |

### Calendar

| Column | Meaning |
|---|---|
| `month` | Calendar month name |
| `month_index` | Study month, 1–24 |
| `calendar_year` | 2018 or 2019, derived from the month order (see the Step 1 limits) |
| `study_quarter` | Study quarter, 1–8 |
| `day_of_week` | Weekday of the session |
| `working_day` | Official working day, as recorded in the raw data |
| `am_pm` | `morning` or `afternoon` |
| `clinic_day_candidate` | Candidate day number joining a morning and its afternoon. Not proven |
| `clinic_day_status` | `paired` or `single` |

### Patient and visit

| Column | Meaning |
|---|---|
| `visit_no` | Visit number for this condition. Blank on 1 row |
| `visit_no_step` | Change from the patient's previous row |
| `episode_index` | Course of treatment for this patient, starting at 1. Rises on a falling number or a return to visit 1 |
| `first_visit` | `visit_no` equals 1 |
| `gender` | `F` or `M` |
| `main_cancer` | Cancer is the main purpose of the visit (raw column `M.Cancer`) |
| `secondary_cancer` | Patient has a cancer other than the main purpose of the visit (raw column `S.Cancer`). Can be true together with `main_cancer` |
| `any_cancer` | Either cancer flag |
| `address` | `In the city`, `Out of city`, `Out of province` or `Unknown` |

### Times

| Column | Meaning |
|---|---|
| `start_time` | Clock time the physician opened the patient's electronic record |
| `pay_time` | Clock time the patient paid for the prescription, after the consultation. Blank on 314 rows |
| `start_s`, `pay_s` | The same times in seconds |
| `next_start_s` | Next patient's start on the full list. Blank for the last patient |
| `gap_to_next_s` | `next_start_s − start_s` |
| `start_to_pay_s` | `pay_s − start_s` |

### Duration and measurement

| Column | Meaning |
|---|---|
| `serv_time_s` | `min(gap_to_next_s, start_to_pay_s)`. Blank on 28 rows |
| `serv_time_min` | The same in minutes |
| `end_class` | How the record ended: `next_start`, `next_start_no_pay`, `payment_nonfinal`, `payment_final` or `no_end_observed` |
| `idle_after_s` | Visible idle time before the next patient. Above 0 only after `payment_nonfinal` records |
| `next_patient_filtered` | The next visit was removed by the authors' filter |
| `prev_visit_short` | The previous visit was under 3 minutes |

### Filter and flags

| Column | Meaning |
|---|---|
| `author_kept` | In the authors' released file |
| `filter_reason` | `kept`, `under_3_min`, `over_60_min`, `no_end_time` or `no_visit_no` |
| `repeat_in_session` | Same patient appears twice in this session |
| `history_left_censored` | Patient's first row in the data is above visit 1, so earlier visits are unseen |

### Data versions

| Column | Meaning |
|---|---|
| `in_v1_original` | The released visits |
| `in_v2_no_final` | V1 without true last patients |
| `in_v3_measurement_aware` | V2, `next_start` only, not after a short visit |

## sessions.csv

One row per session: 381 rows, 28 columns. The split and calendar columns match the visit file.

| Column | Meaning |
|---|---|
| `session`, `split`, `inner_split`, `rolling_block` | As above |
| `month`, `month_index`, `calendar_year`, `study_quarter`, `day_of_week`, `working_day`, `am_pm` | As above |
| `clinic_day_candidate`, `clinic_day_status` | As above |
| `n_all` | All visits |
| `n_kept` | Visits in the released file |
| `n_under_3_min`, `n_over_60_min`, `n_no_end_time`, `n_no_visit_no` | Removed visits by reason |
| `first_visit_share` | Share of first visits on the full list |
| `first_start_s`, `last_start_s` | First and last start in the session |
| `first_start_offset_min` | First start minus the usual opening time (08:30 or 14:30, read from the data) |
| `span_of_starts_min` | Last start minus first start |
| `idle_gaps` | Number of visible idle gaps on the full list |
| `idle_min` | Total visible idle minutes on the full list |
| `last_end_s` | End of the last visit. Blank if that visit was filtered out |
| `session_length_min` | `last_end_s` minus first start. Includes payment delay |
