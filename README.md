# Melbourne Cup Top-3 Prediction

Predicts each runner's chance of finishing in the top three of the Melbourne Cup.

## Current pipeline

- **Data:** `data/verified/` holds Wikipedia-checked results (barrier, weight, finishing order). `data/market/cup_bsp.csv` holds Betfair Starting Prices for the Cups since 2020. The old `data/historical/` CSVs are used for the comparison in `docs/verification_report.md` and, since the 12-Cup study, as the bookmaker SP price source for 2012-2015 and 2017 in `src/market_history.py` / `scripts/walk_forward.py` (only their `odds` column; results still come from `data/verified/`). *(Corrected 2026-12-01: this line previously said the historical CSVs were kept only for the comparison.)*
- **Model:** a regularised Plackett-Luce (conditional logit) fitted on the first three finishers of each race, with exact top-3 probabilities.
- **Benchmark:** the Betfair market's normalised implied probabilities.
- **Evaluation:** leave-one-year-out, per-race log loss, race-level bootstrap. `docs/evaluation_report.md` gives the verdict: on the 2020-2025 market years the combined model did not beat the market (top-3 log loss +0.408 nats, 95% CI includes 0), and over those six Cups the market could not be told apart from uniform guessing (winner log loss 3.365 vs 3.135, top-3 9.295 vs 9.270, CI for the top-3 difference [-1.521, +1.538]), while the weight/barrier model and the combined model scored worse than uniform on top-3 log loss (9.619 and 9.703 vs 9.270). The fixed rule therefore uses market-only probabilities, so predictions carry no information beyond the odds supplied. Nothing here shows a betting edge.
- **Predictions:** `predictions/` holds hand-written betting cards. No model prediction has been frozen: there is no committed `predictions/2026_melbourne_cup.csv` and no `freeze-2026-cup` tag, so the 2026 Cup was not a clean out-of-sample test of the model. `python -m src.predict_cup` writes that CSV locally; a frozen prediction only counts if it is committed and tagged before the race.

### Commands

    python -m pytest                              # all tests
    python scripts/fetch_cup_bsp.py               # download Cup BSP from Betfair
    python scripts/compare_historical.py          # check verified files, compare with old CSVs
    python -m src.evaluate                        # leave-one-year-out report
    python -m src.predict_cup data/processed/2026_lineup_provisional.csv
    python -m src.strategies                      # replay bet shapes on past Cups (docs/strategy_report.md)

Run all commands from the repository root. `data/processed/` is gitignored, so the lineup CSV is a local file; its `odds` column must hold decimal win odds from the bookmaker you will bet with (the model's market features were trained on Betfair BSP).

## Legacy (do not use for decisions)

`src/train_models.py`, `src/predict.py`, `src/advanced_models.py`, `src/predict_advanced.py`, `src/cli.py` and `src/data_fetch.py` are the original pipeline. It began as an XGBoost + LSTM ensemble; that code was removed in commit 7896d55 (November 2025), and what is left is a logistic-regression top-3 classifier (`train_models.py`) plus logistic / random-forest / gradient-boosting experiments (`advanced_models.py`). They were trained on partly synthetic data, scored finishing position instead of each race's field, and were tuned toward the 2025 result (`advanced_models.py` picks its "best" model by its score on the 2025 winners).

Fake or random data in the legacy layer: `create_data_from_format.py` wrote made-up 2021-2023 fields into `data/historical/` (the 2023 file lists runners that did not start and margins in even 0.5-length steps; _corrected 2026-12-02: only the 2023 file is still its output, 2021 and 2022 were overwritten by `process_raw_data.py` in commit ad20f60_), and `process_raw_data.py`, `parse_2025_data.py` and the mock generator in `src/data_fetch.py` fill age, wins, places and recent race times with `np.random`. No pattern found in those columns is real. How the legacy model did on 2025 cannot be checked from this repository: `analyze_failure.py` needs `results.csv` and `data/processed/2025_lineup.csv`, and the training metrics were written to `models/evaluation_results.json`, all of which are gitignored and not committed. They are kept for reference only.

## Legacy pipeline reference

Everything below describes the legacy pipeline (mock data, logistic regression, MAE/RMSE; the XGBoost/LSTM parts it mentions no longer exist) and is not used for current predictions. Use the commands in "Current pipeline" above.

## Project Structure

```
melbourne-cup-predict/
├── data/
│   ├── raw/              # Raw scraped/downloaded data
│   ├── processed/        # Cleaned and preprocessed data
│   └── historical/       # Historical Melbourne Cup data
├── models/               # Saved trained models
├── src/
│   ├── data_fetch.py     # Data collection and cleaning
│   ├── train_models.py   # Model training and evaluation
│   ├── predict.py        # Prediction logic
│   └── cli.py            # CLI interface
├── requirements.txt
└── README.md
```

## Installation

1. Clone the repository:

```bash
git clone <repository-url>
cd Melbourne-Cup-Predict-ML-Horse-Number
```

2. Create a virtual environment:

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Quick Start

1. **Install dependencies:**

```bash
pip install -r requirements.txt
```

2. **Train models** (uses mock historical data if none provided):

```bash
python src/train_models.py
```

3. **Make predictions:**

```bash
python src/cli.py --year 2024
```

### Training Models

First, ensure you have historical Melbourne Cup data in `data/historical/`. The system will generate mock historical data if none is available. Then train the models:

```bash
python src/train_models.py
```

This will:

- Load and preprocess historical data
- Train a logistic-regression top-3 classifier with a grid search (the XGBoost and LSTM models were removed in 7896d55)
- Evaluate it and save it to the `models/` directory

### Making Predictions

For a specific year's Melbourne Cup:

```bash
python src/cli.py --year 2024 --input data/processed/2024_lineup.csv
```

Or use default settings (generates mock data if no input provided):

```bash
python src/cli.py
```

### Command-Line Options

**CLI Options (`src/cli.py`):**

- `--year`: Year of Melbourne Cup (default: current year)
- `--input`: Path to input data file (CSV/JSON format)
- `--output`: Path to save results CSV (default: results.csv)
- `--model-dir`: Directory containing trained models (default: models)
- `--top-n`: Number of top predictions to display (default: 3)
- `--verbose`: Display full predictions table

**Prediction Script (`src/predict.py`):**

- `--input`: Path to input data file
- `--year`: Year of Melbourne Cup
- `--output`: Path to save results CSV
- `--model-dir`: Directory containing trained models

## Getting Data

The system has three ways to get data:

1. **Mock Data (Automatic)**: The system generates mock data automatically if no historical data is found. You can start training immediately!

2. **Manual Preparation**: Place CSV files in `data/historical/` named `melbourne_cup_YYYY.csv` (see `DATA_GUIDE.md` for format details)

3. **Generate Sample Data**: Run `python generate_sample_data.py` to create sample files

See `DATA_GUIDE.md` for detailed instructions on data sources, formats, and preparation.

## Input Data Format

The input CSV/JSON should contain the following columns:

- `horse_number`: Horse number (1-24)
- `horse_name`: Name of the horse
- `age`: Age of the horse
- `weight`: Weight carried (kg)
- `trainer`: Trainer name
- `jockey`: Jockey name
- `barrier`: Barrier position (1-24)
- `track_condition`: Track condition (e.g., "Good", "Soft")
- `distance`: Race distance (typically 3200m for Melbourne Cup)
- `wins`: Career wins
- `places`: Career places
- `recent_race_times`: Recent race times (comma-separated or JSON)
- `odds`: Starting odds (optional)

## Output Format

The system outputs a formatted table:

```
Horse Number | Horse Name     | Predicted Probability (Top 3)
---------------------------------------------------------
3            | Without A Fight | 0.72
5            | Soulcombe       | 0.65
12           | Serpentine      | 0.58
```

Results are also saved to `results.csv` by default.

## Code Structure

- `src/data_fetch.py`: Data collection, cleaning, and preprocessing
- `src/train_models.py`: Model training and evaluation
- `src/predict.py`: Prediction engine with ensemble logic
- `src/cli.py`: Command-line interface for predictions

## Evaluation Metrics

- **MAE**: Mean Absolute Error
- **RMSE**: Root Mean Squared Error
- **Top-3 Accuracy**: Percentage of correctly predicted top-3 finishers

## License

This project is for educational purposes.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
