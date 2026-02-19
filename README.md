# Sleep-Pain-Gait Mediation Analyses

Reproducible analysis code for behavioral mediation models examining how sleep disturbance affects gait velocity through pain and cognitive pathways.

## Quick Start

```bash
pip install -r requirements.txt
python run_analyses.py --data your_data.csv
```

## Analyses

### Paper analyses (run by default)

| # | Analysis | Command | Models | Output |
|---|---|---|---|---|
| 1 | **Two-part mediation**: Sleep → Pain → Gait | `--analysis twopart` | 24 | `twopart_mediation_results.csv` |
| 2 | **Standard mediation**: Pain → Cognition → Gait | `--analysis standard` | 15 | `standard_mediation_results.csv` |
| 3 | **Serial mediation**: Sleep → Pain → Cognition → Gait | `--analysis serial` | 120 | `serial_mediation_results.csv` |
| 4 | **Summary table** (Word document) | `--analysis summary_table` | — | `summary_results_table.docx` |

Running with `--analysis all` (default) executes analyses 1–3 and the summary table.

### Supplementary analyses (require `--supplementary`)

These exploratory analyses were not reported in the paper (all yielded null results). They require PCA composites computed from the cognitive tests.

| # | Analysis | Command | Models | Output |
|---|---|---|---|---|
| 5 | **Moderated mediation**: Cognition moderates Pain → Gait | `--analysis cogmod_bpath` | 168 | `cogmod_bpath_results.csv` |
| 6 | **Moderated mediation**: Cognition moderates Sleep → Pain | `--analysis cogmod_apath` | 120 | `cogmod_apath_results.csv` |
| 7 | **Standard mediation**: Sleep → Cognition → Gait | `--analysis sleep_cog_gait` | 56 | `sleep_cog_gait_results.csv` |

## Usage

```bash
# Run paper analyses (default: 10,000 bootstrap resamples)
python run_analyses.py --data data.csv

# Run a specific analysis
python run_analyses.py --data data.csv --analysis twopart

# Run all analyses including supplementary
python run_analyses.py --data data.csv --supplementary

# Quick smoke test (100 bootstraps)
python run_analyses.py --data data.csv --n-boot 100

# Custom output directory and seed
python run_analyses.py --data data.csv --outdir my_results/ --seed 123
```

### CLI Arguments

| Argument | Default | Description |
|---|---|---|
| `--data` | *(required)* | Path to input CSV |
| `--analysis` | `all` | Which analysis to run |
| `--supplementary` | off | Include supplementary analyses (5–7) when using `--analysis all` |
| `--outdir` | `results/` | Output directory for CSVs and Word doc |
| `--n-boot` | `10000` | Number of bootstrap resamples |
| `--seed` | `42` | Random seed for reproducibility |

## Data Format

See [`example_data/README.md`](example_data/README.md) for the expected CSV format and column names.

To use your own column names, edit the `COLUMN_CONFIG` dictionary at the top of `run_analyses.py`.

## Statistical Methods

- **Two-part mediation** for zero-inflated pain mediators (Valeri & VanderWeele, 2015): Part 1 (logistic) models P(Pain > 0), Part 2 (OLS) models Pain | Pain > 0
- **Standard OLS mediation** for continuous mediators (cognition)
- **Serial mediation** combines two-part (for pain) and OLS (for cognition) in a single chain
- **Bias-corrected and accelerated (BCa) bootstrap** confidence intervals and p-values (Efron, 1987)
- **Benjamini-Hochberg FDR** correction within analysis families

## Requirements

- Python 3.8+
- numpy, scipy, pandas, scikit-learn
- python-docx (for summary table only)

## License

This code accompanies a specific publication. Please cite the paper if you use or adapt these methods.
