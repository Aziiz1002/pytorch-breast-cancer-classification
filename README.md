# Breast Cancer Classification with PyTorch

An educational binary-classification project using a Multi-Layer Perceptron (MLP)
on the Wisconsin Breast Cancer Diagnostic dataset available through
`sklearn.datasets.load_breast_cancer`.

> **Disclaimer:** This project is for learning and experimentation only. It is
> not a medical device and must not be used to diagnose, screen, or guide
> treatment decisions.

## Project overview

The notebook covers:
- Exploratory data analysis and data-quality checks.
- Stratified train/validation/test splitting (approximately 60% / 20% / 20%).
- Feature standardization with `StandardScaler`, fitted on training data only.
- A PyTorch MLP for binary classification.
- Seven controlled configurations varying learning rate, architecture, and activation.
- Model selection using validation F1-score, with ROC-AUC and validation loss as tie-breakers.
- Final evaluation on a held-out test set.
- Export of the selected model and fitted scaler.
- A Streamlit interface for an educational demonstration.

## Dataset

The notebook loads the Breast Cancer Wisconsin (Diagnostic) dataset using
scikit-learn's `load_breast_cancer(as_frame=True)`. It contains 569 samples and
30 numeric features. The target is remapped so that `1` represents malignant
and `0` represents benign.

Original dataset reference:
[UCI Machine Learning Repository — Breast Cancer Wisconsin (Diagnostic)](
https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
).

## Repository structure

```text
.
├── MLP_Breast_Cancer_Classification.ipynb
├── app.py
├── requirements.txt
├── artifacts/
│   ├── mlp_model.pt
│   └── scaler.joblib
├── data/
│   └── README.md
└── results/
    └── README.md
```

The `artifacts/` files are the model and scaler exported by the notebook.
If you rerun the notebook, these files will be regenerated.

## Setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the notebook

```bash
jupyter notebook MLP_Breast_Cancer_Classification.ipynb
```

Run the notebook cells in order. The notebook trains and compares seven
configurations, selects a model using validation results, evaluates it once
on the held-out test set, and exports the model and scaler to `artifacts/`.

## Run the Streamlit demo

The repository includes the exported model and scaler. After installing the
requirements, run:

```bash
streamlit run app.py
```

The app accepts the 30 feature values and displays the model's predicted class
and estimated malignant-class probability. This is a model output, not a
clinical risk estimate.

## Recorded test-set results

The notebook currently contains the following recorded results for its
fixed stratified split:

| Metric | Test result |
|---|---:|
| Accuracy | 0.9649 |
| Precision | 0.9750 |
| Recall | 0.9286 |
| F1-score | 0.9512 |
| ROC-AUC | 0.9950 |

The recorded classification report shows 3 false negatives among 42 malignant
test samples. These results are specific to this split and are not evidence
of clinical validity or performance on external data.

## Limitations and possible next steps

- The dataset is relatively small and comes from a historical collection.
- Evaluation uses one train/validation/test split.
- No external validation has been performed.
- The false negatives matter in this domain and should be discussed.
- Possible extensions include repeated stratified cross-validation,
  threshold analysis, probability calibration, and comparison with
  simpler baseline models.

## Technologies

Python · PyTorch · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn ·
Streamlit · Jupyter
