# NYC Taxi: Trip Duration Regression and Tip Classification

[![tests](https://github.com/dhairyab0069/nyc-taxi-duration-tip-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/dhairyab0069/nyc-taxi-duration-tip-prediction/actions/workflows/tests.yml)

Two supervised learning tasks on real NYC TLC yellow taxi records, each solved with
a ladder of models from a simple baseline to gradient boosting and a neural network.

| Task | Type | Target | Main metric |
|------|------|--------|-------------|
| `duration` | Regression | Trip duration in minutes | MAE (minutes) |
| `tip` | Classification | Whether a card-paid trip is tipped | AUROC |

## Models

| Name | What it is |
|------|------------|
| `baseline` | Median duration per route (fallback: pickup zone, then global). Tip rate per pickup zone. |
| `linear` | Ridge / logistic regression on scaled numeric and one-hot categorical features |
| `hgb` | scikit-learn histogram gradient boosting with cross-fitted target encoding for zones and routes |
| `lightgbm` | LightGBM with native categorical zones and early stopping |
| `mlp` | PyTorch MLP with learned embeddings for zones, hour, weekday, rate code, vendor |

## Protocol

- Data: January 2024 for training and validation (90/10 split), February 2024 for testing
- Cleaning: drops trips under 1 minute or over 3 hours, zero or over 100 miles, non-positive fares, zone IDs outside 1–265, and records stamped outside the month
- Duration target is modeled as log1p(minutes) and evaluated in minutes
- Tip task uses card payments only, since cash tips are not recorded
- Leakage checks: the duration task never sees fare or duration; the tip task never sees tip or total amount (enforced in tests)

## Data

NYC Taxi and Limousine Commission (TLC) yellow taxi trip records, January and February 2024, as monthly Parquet files
(about 50 MB each). They are public; see the [TLC trip record page](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).
`scripts/download_data.sh` fetches them from the TLC's public CloudFront host
(`https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_<YYYY-MM>.parquet`) into `data/`, which is git-ignored.
To use other months, change `data.train_month` and `data.test_month` in `configs/default.yaml` and download those files.

## Setup and run

```bash
pip install -e ".[dev]"            # Python 3.9+; add --extra-index-url https://download.pytorch.org/whl/cpu for CPU-only torch
pytest                             # 14 tests on synthetic trips, about 20 s, no data needed
ruff check .                       # lint
bash scripts/download_data.sh
python scripts/run.py --task duration
python scripts/run.py --task tip
```

Override config values from the command line:

```bash
python scripts/run.py --task tip --set models=[hgb,lightgbm] data.n_train=300000
```

On SLURM: `sbatch scripts/slurm_setup.sh` once (environment, data, tests), then `sbatch scripts/slurm_run.sh`. Outputs go to `runs/<task>/`.

## Structure

```
configs/default.yaml      data months, sample sizes, model hyperparameters
src/taxi/data.py          loading and cleaning
src/taxi/features.py      feature engineering and leakage rules
src/taxi/models.py        baseline, linear, HGB, LightGBM behind one interface
src/taxi/mlp.py           PyTorch MLP with embeddings
src/taxi/metrics.py       regression and classification metrics
scripts/run.py            train all models, evaluate on val and next month, save test predictions
tests/                    cleaning, leakage, metrics, features, baseline fallback and model sanity checks on synthetic data (14 tests)
.github/workflows/        CI: ruff and pytest on every push
runs/                     results.json for each task (prediction parquet files are git-ignored)
```

