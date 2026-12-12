# Sleep, Pain, Cognition and Gait: Indirect-Association Analyses

Analysis code for the manuscript on the association of sleep disturbance with gait velocity through pain and
processing speed in community-dwelling older adults (UPBEAT study; *The Journal of Pain*, in revision).

Three analyses, all adjusted for age and sex (and education where cognition is the outcome):

| Analysis | Paths | Models |
|---|---|---|
| 1 | Sleep → Pain → Gait (two-part model for pain) | 8 (PSQI global score and its 7 components) |
| 2 | Sleep → Pain → Cognition → Gait (serial, two-part model for pain) | 32 (8 sleep × 4 cognitive measures) |
| 3 | Pain → Cognition → Gait (ordinary least squares) | 4 (cognitive measures) |

The participant data are not public. The expected file format is described in
[`example_data/README.md`](example_data/README.md). The model-level results behind every table and figure are in
[`results/`](results/) (see [Results in this repository](#results-in-this-repository)).

## What reproduces what

| In the manuscript | Step | Output |
|---|---|---|
| Table 1 (Analysis 1) | `ie_run.py` → `ie_summarize.py` | `results/revision/table_twopart.csv` |
| Table 2 (Analysis 2, Trail Making Test A) and Table S3 (all 32 serial models) | `ie_run.py` → `ie_summarize.py` | `results/revision/table_serial.csv` |
| Table 3 (Analysis 3) | `ie_run.py` → `ie_summarize.py` | `results/revision/table_standard.csv` |
| Figures 2 and 3; Figures S9–S11 (other cognitive measures) | `ie_plot.py` | `figures/revision/ie_fig_twopart_parts.*`, `ie_fig_serial_<measure>_parts.*` |
| Values along the sleep scale quoted in the Results (at scores 4 and 10, per 1-point step) and the areas of Appendix A | `ie_summarize.py` | `results/revision/levels_twopart.csv`, `levels_serial.csv` |
| Table S6 (adjustment for depressive symptoms and anxiety) | `ie_run.py --extra-covs` → `ie_summarize.py --indir` | `results/revision_mood/table_*.csv` |
| Unadjusted estimate in the mood-adjusted sample (Results, sensitivity analyses) | `ie_run.py --complete-on` | `results/revision_mood_sample/table_twopart.csv` |
| Table S7 (robustness to unmeasured confounding) | `ie_confound.py` | `results/revision/table_confounding.csv`, `table_confounding_benchmarks.csv` |
| Tables S1, S2, S4, S5 and Figures S1–S8, S12–S15 (descriptive statistics, Cook's distance, leave-one-out) | `outlier_diagnostics.py`, models `twopart 0`, `serial 0`, `standard 0` | `figures/<analysis>_<index>/` (figures and `stats.json`) |
| Figure 1 (path diagram) | `mediation_diagrams.py` | `figures/mediation_diagram_unified.png` |
| Word versions of Tables 1–3 | `ie_tables_docx.py` (cell contents from the CSV tables) | — |

Not produced by this code: the Sample Characteristics paragraph of the Results (descriptive statistics of the
whole cohort), which is unchanged from the original submission.

## How to run

```bash
pip install -r requirements.txt        # or: conda env create -f environment.yml
```

One model per call (10,000 bootstrap resamples by default; about two minutes for an Analysis 1 model on one CPU):

```bash
python ie_run.py --data data.csv --analysis twopart  --model 0     # models 0-7
python ie_run.py --data data.csv --analysis serial   --model 0     # models 0-31
python ie_run.py --data data.csv --analysis standard --model 0     # models 0-3
```

All models as SLURM arrays (CPU only; edit the `#SBATCH` lines of `ie_submit.sh` for your cluster):

```bash
sbatch --array=0-7  --job-name=ie_twopart  ie_submit.sh twopart  data.csv
sbatch --array=0-31 --job-name=ie_serial   ie_submit.sh serial   data.csv
sbatch --array=0-3  --job-name=ie_standard ie_submit.sh standard data.csv
```

Then, from the saved model outputs only (no data needed, seconds):

```bash
python ie_summarize.py                 # FDR, table_<analysis>.csv, levels_<analysis>.csv
python ie_plot.py                      # figures/revision/*.png and *.pdf
```

Sensitivity analyses:

```bash
# Depressive symptoms (BDI-II without its sleep item) and trait anxiety (STAI) in every equation
sbatch --array=0-7  --job-name=mood_twopart  ie_submit.sh twopart  data_covariates.csv 10000 bdi_nosleep,stai_t results/revision_mood
sbatch --array=0-31 --job-name=mood_serial   ie_submit.sh serial   data_covariates.csv 10000 bdi_nosleep,stai_t results/revision_mood
sbatch --array=0-3  --job-name=mood_standard ie_submit.sh standard data_covariates.csv 10000 bdi_nosleep,stai_t results/revision_mood
python ie_summarize.py --indir results/revision_mood

# The unadjusted PSQI global model in the participants of the mood-adjusted run
python ie_run.py --data data_covariates.csv --analysis twopart --model 0 \
    --complete-on bdi_nosleep,stai_t --outdir results/revision_mood_sample
python ie_summarize.py --indir results/revision_mood_sample

# Robustness values (closed form, no resampling)
python ie_confound.py --data data_covariates.csv --benchmarks bdi_nosleep,stai_t

# Influential observations: Cook's distance per regression path and leave-one-out refits
python outlier_diagnostics.py --analysis twopart  --model 0 --data data.csv
python outlier_diagnostics.py --analysis serial   --model 0 --data data.csv
python outlier_diagnostics.py --analysis standard --model 0 --data data.csv
```

`data_covariates.csv` is the analysis file with two more columns, `bdi_nosleep` and `stai_t`
(`desc_compute.py --dataset-out` scores them from the item-level export).

Model index order: sleep measure (PSQI global score, then C1–C7), and within each sleep measure the cognitive
measure (Trail Making Test A, Trail Making Test B, Stroop Color-Word, Stroop Interference).

## Methods in brief

**Two-part model for pain.** Many participants report no pain, so pain ($M_1$) is modeled in two parts: a
logistic regression for the probability of any pain, $P(x) = P(M_1 > 0 \mid x)$, and a linear regression for
pain severity among those with pain, $\mu(x) = E[M_1 \mid M_1 > 0, x]$. The expected pain score at sleep level
$x$ is $E[M_1 \mid x] = P(x)\,\mu(x)$, with the covariates at their sample means, and its rate of change with
sleep is the marginal $a_1$-path

$$a_1^*(x) = \gamma_1 P(x)\,[1 - P(x)]\,\mu(x) + a_1 P(x)$$

where $\gamma_1$ is the logistic coefficient of sleep and $a_1$ the linear one.

**Indirect association and its two parts.** The local indirect association is $a_1^*(x)\,b_1$ (PSQI global
score, per point); for the 0–3 components it is reported per 1-point step, $b_1\,(E[M_1 \mid k+1] - E[M_1 \mid k])$.
One number per model is the contrast between the 25th and the 75th percentile of the sleep measure,
$b_1\,(E[M_1 \mid x_{75}] - E[M_1 \mid x_{25}])$. Every one of these is split exactly into a part due to the
presence of pain and a part due to pain severity: $b_1 \gamma_1 P(1-P)\mu$ and $b_1 a_1 P$ locally, and
$b_1\,\Delta P\,\bar{\mu}$ and $b_1\,\Delta\mu\,\bar{P}$ for a step or a contrast (means over its two ends). In
the serial models $d_2 b_2$ takes the place of $b_1$.

**Inference.** Case-resampling bootstrap (10,000 resamples) with bias-corrected and accelerated (BCa)
intervals. For quantities along the sleep scale: 95% simultaneous bands (the BCa interval at a stricter level,
calibrated on the resamples) and one global p-value per model. Benjamini–Hochberg FDR within each family of
tests.

**Effect sizes.** $R^2_{med}$ (Fairchild et al., 2009), extended to the serial path by commonality analysis
(Mood, 1969), and the partial $r^2$ of each path, as shares of the variance of gait velocity after age and sex.

**Unmeasured confounding.** Robustness values of the mediator–outcome paths (Cinelli & Hazlett, 2020).

## Results in this repository

Model-level results only; no participant-level data.

- `results/revision/table_{twopart,serial,standard}.csv`: one row per model (estimates, intervals, p-values,
  FDR, effect sizes).
- `results/revision/levels_{twopart,serial}.csv`: every effect along sleep at each sleep level, with pointwise
  and simultaneous limits.
- `results/revision/table_confounding.csv`, `table_confounding_benchmarks.csv`.
- `results/revision_mood/table_*.csv`, `results/revision_mood_sample/table_twopart.csv`.

The per-model outputs of `ie_run.py` (`<analysis>_<index>.json` with the curves, and `.npz` with the bootstrap
and jackknife draws) and the figures are not tracked.

The pipeline is deterministic (seed 42). A complete rerun from the data on 2026-12-12 (all 89 models, the
confounding analysis, the influential-observation diagnostics, tables and figures) reproduced these files and
the figures of the manuscript exactly.

## Scripts

| File | Role |
|---|---|
| `ie_core.py` | The two-part mediator, effects along sleep and their two parts, bootstrap, BCa bands, effect sizes |
| `ie_run.py` | Fits and bootstraps one model; writes its JSON and NPZ |
| `ie_summarize.py` | FDR and the result tables (reads the JSON files only) |
| `ie_plot.py` | Figures (reads the JSON files only) |
| `ie_confound.py` | Robustness to an unmeasured confounder |
| `ie_tables_docx.py` | Tables 1–3 as Word tables |
| `outlier_diagnostics.py`, `submit_diagnostics.sh` | Influential-observation diagnostics |
| `desc_compute.py`, `desc_docx.py` | Scoring of the covariates and participant characteristics |
| `mediation_diagrams.py` | Figure 1 |
| `run_analyses.py`, `summarize.py`, `submit.sh` | The pipeline of the original submission (see below) |

[`FUNCTIONS.md`](FUNCTIONS.md) lists every function.

## The pipeline of the original submission

`run_analyses.py` → `summarize.py` produced the tables of the original submission
(`results/*_mediation_results.csv`). It is kept because the revision reuses its data loading, regression, BCa
and FDR functions, and Analysis 3 is run exactly as submitted.

Its two-part and serial functions (`twopart_mediation_no_mod`, `serial_mediation`) compute the change in
expected pain as $\gamma_1\,\mu + a_1 P$, without the factor $P(1-P)$ that turns the logistic coefficient into a
change in probability. This overstated the pain-related indirect associations and was corrected in the revision
(`ie_core.expected_mediator`). Do not use those two functions; the minimal clinically important difference and
V% columns of that pipeline are not used in the revised manuscript either.

## Requirements

Python 3.10 or later with numpy, scipy, pandas, matplotlib, tqdm and python-docx (Word tables only). Tested with
Python 3.10.2, numpy 2.2.6, scipy 1.15.3, pandas 2.3.3 and matplotlib 3.10.8.

## References

- Cinelli C, Hazlett C. Making sense of sensitivity: extending omitted variable bias. *J R Stat Soc Series B*. 2020;82(1):39–67.
- Efron B. Better bootstrap confidence intervals. *J Am Stat Assoc*. 1987;82(397):171–185.
- Fairchild AJ, MacKinnon DP, Taborga MP, Taylor AB. R² effect-size measures for mediation analysis. *Behav Res Methods*. 2009;41(2):486–498.
- Mood AM. Macro-analysis of the American educational system. *Oper Res*. 1969;17(5):770–784.

## License

This code accompanies a specific publication. Please cite the paper if you use or adapt these methods.
