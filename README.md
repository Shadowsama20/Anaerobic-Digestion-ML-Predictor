# Anaerobic Digestion ML Predictor
![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?logo=scikit-learn&logoColor=white)


A machine learning pipeline that estimates methane (CH₄) yield from anaerobic digestion of organic waste using a Random Forest regressor, with an interactive Gradio web interface for inference.

## Project Overview

Anaerobic digestion is a biological process in which microorganisms break down organic waste, such as food scraps, agricultural residues, and sewage sludge, in the absence of oxygen. The process produces biogas, typically 50–70% methane, which can be used as a renewable energy carrier and reduces the greenhouse gas emissions that would otherwise arise from uncontrolled decomposition in landfills. Its performance depends strongly on operating conditions: pH, temperature, organic loading rate, and hydraulic retention time all influence microbial activity and therefore yield.

This project explores whether a data-driven model can approximate the relationship between these operating parameters and methane yield. It is intended as a proof of concept for digester performance estimation and for early-stage process screening. The bundled dataset is **synthetic**, generated from simplified empirical response curves with added noise, so the model demonstrates the pipeline rather than providing calibrated predictions for real plants.

### Input features

| Feature | Range | Description |
|---|---|---|
| `pH_level` | 6.5 – 8.0 | Acidity of the digester slurry |
| `temperature_C` | 30 – 55 °C | Operating temperature (mesophilic to thermophilic) |
| `organic_loading_rate` | 1.0 – 4.0 | Organic matter fed per unit reactor volume per day |
| `retention_time_days` | 15 – 40 days | Average time the substrate remains in the digester |

**Target:** `methane_yield_L_CH4`, specific methane yield in litres of CH₄ per kilogram of volatile solids added (L CH₄/kg VS).

## Repository Structure

```
Anaerobic-Digestion-ML-Predictor/
├── app.py                  # Gradio web interface for predictions
├── data/
│   └── waste_metrics.csv   # Generated dataset (200 rows)
├── models/
│   └── rf_model.joblib     # Trained model (created by training, git-ignored)
├── scripts/
│   └── generate_data.py    # Synthetic dataset generator
├── src/
│   └── train.py            # Training and evaluation pipeline
├── tests/                  # Automated tests (pytest)
├── .github/workflows/      # Continuous integration
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt        # Pinned runtime dependencies
└── requirements-dev.txt    # Runtime dependencies plus pytest
```

## Local Installation

Requires Python 3.11 or newer. Dependencies are pinned to versions tested on Python 3.11–3.14.

It is recommended to use an isolated virtual environment so that dependencies do not conflict with other projects.

```sh
# 1. Clone the repository and enter it
git clone https://github.com/Shadowsama20/Anaerobic-Digestion-ML-Predictor.git
cd Anaerobic-Digestion-ML-Predictor

# 2. Create and activate a virtual environment
python -m venv venv

# macOS / Linux
source venv/bin/activate
# Windows (PowerShell)
venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt
```

## Model Training

Run the commands below from the project root.

```sh
# Generate the synthetic dataset (writes data/waste_metrics.csv)
python scripts/generate_data.py

# Train the Random Forest, evaluate it, and save the model
python src/train.py
```

The training script performs an 80/20 train–test split, runs 5-fold cross-validation on the training portion, fits a `RandomForestRegressor` with 300 trees, and reports:

- **5-fold CV R²** (mean ± standard deviation) on the training portion, a check that performance is stable across folds
- **RMSE** (root mean squared error) in L CH₄/kg VS, the typical prediction error in the target's own units
- **R²** (coefficient of determination), the proportion of variance in the test set explained by the model
- **Feature importances**, the relative contribution of each input to the forest's splits

The fitted model is saved to `models/rf_model.joblib`. Because model binaries are git-ignored, training must be run once on each new clone before the web app can start.

## Web App Usage

After training, launch the interface:

```sh
python app.py
```

Gradio will print a local address, typically `http://127.0.0.1:7860`. Open it in a browser, adjust the four sliders for pH, temperature, organic loading rate, and retention time, and the predicted methane yield in L CH₄/kg VS updates in the output field. If the model has not been trained yet, the app exits with a message telling you which commands to run.

## Tests

```sh
pip install -r requirements-dev.txt
python -m pytest
```

The tests generate data and train a model in temporary directories, so they never overwrite `data/` or `models/`. GitHub Actions runs them on Python 3.11–3.14 for every push and pull request.

## License

MIT. See [LICENSE](LICENSE).

## Technologies

- Python, pandas, NumPy
- scikit-learn (RandomForestRegressor, evaluation metrics)
- joblib (model serialisation)
- Gradio (web interface)
