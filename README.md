# NBA Sports Betting Using Machine Learning
<img src="https://github.com/kyleskom/NBA-Machine-Learning-Sports-Betting/blob/master/Screenshots/output.png" width="1010" height="292" />

## Overview
This project predicts NBA game winners and totals (over/under) using team stats and sportsbook odds. It pulls team data from 2007-08 through the current season, builds matchup features, and runs trained models to estimate win probabilities and totals outcomes. It also outputs expected value and optional Kelly Criterion stake sizing.

## Features
- Moneyline and totals predictions (XGBoost and Neural Net models).
- Expected value calculation and optional Kelly Criterion sizing.
- Odds ingest from supported sportsbooks or manual input.
- Data processing pipeline and model training scripts.
- Flask web app for browsing outputs.

## How it works
1. **Collect stats and odds**: `Get_Data` pulls daily team stats from NBA endpoints and stores them in SQLite. `Get_Odds_Data` pulls sportsbook odds and scores from SBR and stores them in a separate SQLite DB.
2. **Build game features**: `Create_Games` merges team stats, odds, scores, and days-rest into a training dataset.
3. **Train models**: XGBoost/NN scripts in `src/Train-Models` fit moneyline and totals models.
4. **Predict today**: `main.py` fetches today’s schedule, builds matchup features, loads trained models, and prints predictions, expected value, and optional Kelly Criterion sizing.

## Requirements
- Python 3.11
- Packages: Tensorflow, XGBoost, NumPy, Pandas, Colorama, Tqdm, Requests, Scikit-learn

Install dependencies:
```bash
pip3 install -r requirements.txt
```

## Quick start
```bash
python3 main.py -xgb -odds=fanduel
```

Odds will be fetched automatically when `-odds` is provided. Supported books:
`fanduel`, `draftkings`, `betmgm`, `pointsbet`, `caesars`, `wynn`, `bet_rivers_ny`

If `-odds` is omitted, the script will prompt for manual odds and totals.

Optional flags:
- `-nn` run neural network model
- `-xgb` run XGBoost model
- `-A` run all models
- `-kc` show Kelly Criterion bankroll fraction

## Prediction markets (Kalshi + Polymarket US)
```bash
python3 main.py -A -odds=kalshi        # moneyline odds from Kalshi, totals from Kalshi's ladder
python3 main.py -A -odds=polymarket    # moneyline odds from Polymarket US
python3 main.py -A -markets            # model win % vs both venues, after taker fees
python3 main.py -A -odds=kalshi -date YYYY-MM-DD
```
Replace `YYYY-MM-DD` with the Eastern game date of an open market. The providers return current quotes only. Closed games have no historical odds lookup. Games without prior stats are skipped. Missing totals or moneylines suppress only the corresponding prediction or price calculation.

American odds include estimated taker fees using Kalshi’s 0.07 coefficient or the Polymarket US market’s fee coefficient (0.0695 fallback). Both APIs are public and require no keys.

The season, stats URL, and schedule file are derived from today's date (schedule auto-downloads from fixturedownload.com). XGBoost uses CUDA when a GPU is present. The NN loader falls back to a Keras 2.14 weight loader on newer TF/Keras (e.g. Colab).

## Flask web app
<img src="https://github.com/kyleskom/NBA-Machine-Learning-Sports-Betting/blob/master/Screenshots/Flask-App.png" width="922" height="580" />

```bash
cd Flask
flask --debug run
```

## Data pipeline and training
Run the following commands from the repository root.

```bash
# Create/update datasets
python -m src.Process-Data.Get_Data
python -m src.Process-Data.Get_Odds_Data
python -m src.Process-Data.Create_Games

# Train models
python -m src.Train-Models.XGBoost_Model_ML --dataset dataset_2012-27 --trials 100 --splits 5 --calibration sigmoid
python -m src.Train-Models.XGBoost_Model_UO --dataset dataset_2012-27 --trials 100 --splits 5 --calibration sigmoid
python -m src.Train-Models.NN_Model_ML --dataset dataset_2012-27
python -m src.Train-Models.NN_Model_UO --dataset dataset_2012-27
python -m src.Train-Models.Logistic_Regression_ML --dataset dataset_2012-27 --trials 50 --splits 5 --calibration sigmoid
python -m src.Train-Models.Logistic_Regression_UO --dataset dataset_2012-27 --trials 50 --splits 5 --calibration sigmoid
```

### Neural network notes
- NN scripts accept `--dataset`, trial-count, seed, and chronological split flags.
- They train on `dataset_2012-27` and save into `Models/` with metric/parameter-based names.
- Rebuild the leak-free `dataset_2012-27` with Create_Games before retraining. NN training and serving prefer `tf_keras` when installed, otherwise native `tf.keras`; both use the standard Adam optimizer (no Keras-2-only legacy optimizer).

### Backfilling missing data
Get_Data normally fetches only new dates in the current season. To fill missing dates:
```bash
python -m src.Process-Data.Get_Data --backfill
```

To backfill a single season:
```bash
python -m src.Process-Data.Get_Data --backfill --season 2025-26
```

### Backfilling odds data
Get_Odds_Data normally fetches only new dates in the current season. To fill missing odds dates:
```bash
python -m src.Process-Data.Get_Odds_Data --backfill
```

To backfill a single season:
```bash
python -m src.Process-Data.Get_Odds_Data --backfill --season 2025-26
```

## Contributing
Contributions are welcome. If you change model behavior or data pipelines, add a note in the README and update any related scripts or docs.
