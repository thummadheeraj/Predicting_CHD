# Coronary Heart Disease Prediction

> **Disclaimer**
> This software is for educational and research purposes only. It is not a
> medical device and must not be used to diagnose, treat, or make decisions
> about any patient.

A desktop application that compares six machine-learning classifiers —
AdaBoost, Decision Tree, Gradient Boosting, Bagging, XGBoost, and LightGBM —
on the South African Heart Disease dataset and predicts coronary heart
disease risk through a CustomTkinter GUI.

## Features

- Side-by-side accuracy of six classifiers
- One-click pipeline: upload, split, train, predict
- Matplotlib accuracy comparison chart
- Audio and visual feedback on prediction
- Fully offline; no network calls

## Installation

Requires Python 3.11 or newer.

```bash
git clone https://github.com/dheerajreddy111/Predicting-Coronary-Heart-Disease.git
cd Predicting-Coronary-Heart-Disease
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

On Linux you may also need: `sudo apt install python3-tk`.

## Usage

```bash
python app.py
```

In the GUI:

1. **Upload Dataset** — load `dataset/CHDdata.csv`
2. **Split Dataset** — 80 / 20 train/test split
3. Click each model button to train and view its accuracy
4. **Plot Results** — comparison bar chart
5. **Run Prediction** — load `dataset/sample_input.csv`

## Dataset

The bundled `dataset/CHDdata.csv` is the South African Heart Disease dataset
(Rousseauw et al., 1983) — 462 records, 9 features, binary `chd` target.

| Feature | Description |
|---|---|
| sbp | Systolic blood pressure |
| tobacco | Cumulative tobacco (kg) |
| ldl | LDL cholesterol |
| adiposity | Adiposity index |
| famhist | Family history of heart disease (Present / Absent) |
| typea | Type-A behavior score |
| obesity | Obesity index |
| alcohol | Current alcohol consumption |
| age | Age at onset |
| chd | Target (1 = present, 0 = absent) |

## Roadmap

- Persist the trained model with `joblib` so the app does not retrain on every launch
- Move blocking sleep calls off the UI thread
- Add unit tests
- Dark mode

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE)

## Acknowledgements

- South African Heart Disease dataset — Rousseauw et al., 1983
- LightGBM, XGBoost, scikit-learn, CustomTkinter
