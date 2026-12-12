# Example Data Format

Place your CSV file here (or anywhere accessible) and pass it via `--data`.

One row per participant. `ie_run.py`, `ie_confound.py` and `outlier_diagnostics.py` read the same file and the
same column names (`COLUMN_CONFIG` in `run_analyses.py`).

## Required Columns

The script expects the following columns. Edit the `COLUMN_CONFIG` dictionary at the top of `run_analyses.py` if your column names differ.

### Outcome
| Variable | Default Column Name | Description |
|---|---|---|
| Gait velocity | `gait_velocity` | Preferred gait speed (cm/s) |

### Covariates
| Variable | Default Column Name | Description |
|---|---|---|
| Age | `demo_age` | Age in years |
| Sex | `demo_gender` | Sex (0/1 coding) |
| Education | `demo_education` | Ordinal 1–6 (1 = less than HS, 6 = doctoral/postgraduate). Used **only** on paths where cognition is the dependent variable. |

### Sleep Variables (PSQI)
| Variable | Default Column Name | Range |
|---|---|---|
| PSQI Total | `psqi_total` | 0-21 |
| C1: Sleep Quality | `psqi_C1_sleep_quality` | 0-3 |
| C2: Sleep Latency | `psqi_C2_sleep_latency` | 0-3 |
| C3: Sleep Duration | `psqi_C3_sleep_duration` | 0-3 |
| C4: Sleep Efficiency | `psqi_C4_sleep_efficiency` | 0-3 |
| C5: Sleep Disturbances | `psqi_C5_sleep_disturbances` | 0-3 |
| C6: Sleep Medication | `psqi_C6_sleep_medication` | 0-3 |
| C7: Daytime Dysfunction | `psqi_C7_daytime_dysfunction` | 0-3 |

### Pain Variable
| Variable | Default Column Name | Range |
|---|---|---|
| WOMAC Pain | `womac_pain` | 0-20 (zero-inflated) |

### Cognitive Variables
| Variable | Default Column Name | Description |
|---|---|---|
| Trail Making A | `bp_trail_a` | Time in seconds (lower = better) |
| Trail Making B | `bp_trail_b` | Time in seconds (lower = better) |
| Stroop Color | `bp_stroop_color_items` | Items completed (higher = better) |
| Stroop Color-Word | `bp_stroop_colorword_items` | Items completed (higher = better) |

**Derived variable** (computed automatically):
- `stroop_interference` = Stroop Color − Stroop Color-Word

### Columns of the Sensitivity Analyses (optional)
| Variable | Column Name | Used by |
|---|---|---|
| BDI-II total without its sleep item (item 16) | `bdi_nosleep` | `ie_run.py --extra-covs`, `--complete-on`; `ie_confound.py --benchmarks` |
| STAI trait anxiety | `stai_t` | the same |

Any other column can be passed the same way. `ie_run.py --pain-var "LABEL=column"` runs the models with another
pain measure.

## Sentinel Values

By default, values of **-88** and **-99** are treated as missing. Edit
`COLUMN_CONFIG['sentinel_values']` if your data uses different codes.

## Minimum Sample Size

Models require N >= 30 complete cases. Two-part models additionally require
at least 10 observations with pain > 0 and at least 3 with pain = 0.
