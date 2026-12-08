<<<<<<< HEAD
# credit-risk-modelling
End-to-end ML project for credit risk classification, model evaluation and fairness analysis.
=======
# Credit Risk Modelling using Machine Learning

A reproducible binary-classification project built with Python and scikit-learn. It estimates whether an applicant belongs to the **good-risk** or **bad-risk** class using a locally supplied copy of the German credit-risk dataset.

> **Educational project only.** This model is not suitable for making real lending, eligibility, pricing, or other high-impact decisions. The dataset is small, the target is a historical label, and the model has not been validated for a real lending population. Use the outputs for learning and experimentation only.

## Project highlights

- Retains all **1,000 rows** rather than deleting records with missing account information.
- Maps `bad` to the positive class (`1`) and `good` to (`0`).
- Excludes `Sex` from model inputs and uses it only for a descriptive subgroup audit.
- Removes the `Unnamed: 0` index column from model inputs.
- Uses a scikit-learn `Pipeline` and `ColumnTransformer` so imputation, scaling, and one-hot encoding are fitted inside each training fold.
- Treats missing savings/checking-account values as an explicit `Missing` category.
- Compares Logistic Regression, Decision Tree, Random Forest, and Extra Trees with stratified cross-validation.
- Selects the model using mean cross-validation Average Precision (PR-AUC), not held-out test performance.
- Tunes the classification threshold using training-only out-of-fold predictions, maximizing F2 to put more weight on detecting bad-risk cases.
- Saves the complete preprocessing and model pipeline in one artifact.
- Reports recall, precision, F1, F2, balanced accuracy, ROC-AUC, Average Precision, confusion matrix, and subgroup metrics.

## Dataset

**The dataset is not included in this repository and is excluded from Git.** You must provide your own local copy of the CSV from a source whose use and redistribution terms you have checked. The project expects the filename `german_credit_data.csv` by default, but you can pass a different local path when training.

To run the training workflow with the default path, create the `data/` directory (it is already present in the repository) and place your local file here:

```text
data/german_credit_data.csv
```

The `data/` directory is Git-ignored, so the CSV remains on your computer and is not included when you run `git add .`. The `.gitkeep` file only preserves the empty directory in Git. Alternatively, keep the CSV outside the project and provide its path using `--data`. If you had already staged the CSV before adding this ignore rule, unstage it with `git rm --cached data/german_credit_data.csv` before committing.

The notebook expects the same default local path. Update `DATA_PATH` in the notebook's setup cell if your CSV is stored elsewhere.

The dataset used to produce the included example reports and model had 1,000 records and these fields:

| Column | Description / use |
|---|---|
| `Age` | Applicant age; numeric model feature |
| `Sex` | Held aside for subgroup auditing; excluded from model training |
| `Job` | Job category; categorical model feature |
| `Housing` | Housing category; categorical model feature |
| `Saving accounts` | Savings category; missing values retained as `Missing` |
| `Checking account` | Checking-account category; missing values retained as `Missing` |
| `Credit amount` | Credit amount; numeric model feature |
| `Duration` | Credit duration; numeric model feature |
| `Purpose` | Credit purpose; categorical model feature |
| `Risk` | Target: `good` or `bad` |
| `Unnamed: 0` | CSV row index; removed before modelling |

Target distribution in the local dataset used for the included example run:

| Risk label | Records | Share |
|---|---:|---:|
| good | 700 | 70% |
| bad | 300 | 30% |

In the local dataset used for the included example run, there were 183 missing values in `Saving accounts` and 394 in `Checking account`. The pipeline does not drop those rows. Instead, it preserves missingness as an explicit categorical value. Counts may differ if you provide a different version of the dataset.

**Dataset provenance and redistribution:** the CSV supplied during development did not include a source URL or a dataset licence. The repository therefore does not redistribute it. Check the provenance and terms for the copy you use. Do not commit the CSV, even if it is stored in the local `data/` folder.

## Repository structure

```text
credit-risk-modelling/
├── data/
│   └── .gitkeep                 # CSV files in this folder are Git-ignored
├── notebooks/
│   └── 01_credit_risk_analysis.ipynb
├── src/
│   └── credit_risk/
│       ├── __init__.py
│       ├── data.py
│       ├── preprocessing.py
│       ├── fairness.py
│       ├── evaluation.py
│       ├── modeling.py
│       ├── train.py
│       └── predict.py
├── tests/
│   └── test_pipeline.py
├── artifacts/
│   └── best_model.joblib
├── reports/
│   ├── model_comparison.csv
│   ├── test_metrics.json
│   ├── model_metadata.json
│   ├── fairness_audit.csv
│   └── figures/
├── .gitignore
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

## Setup

Python 3.10 or newer is recommended.

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd credit-risk-modelling
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
pip install -e .
```

## Add your local dataset and train the models

The CSV is deliberately excluded from the repository. Before training, copy your authorized local dataset into `data/german_credit_data.csv`. Do not remove the data ignore rule from `.gitignore`.

Run from the repository root:

```bash
python -m credit_risk.train --data data/german_credit_data.csv --output . --n-iter 10 --cv 5
```

You can also keep the CSV elsewhere and pass its local path:

```bash
python -m credit_risk.train --data "C:/path/to/german_credit_data.csv" --output . --n-iter 10 --cv 5
```

Options:

- `--data`: path to the dataset CSV.
- `--output`: directory in which to save the model and reports.
- `--n-iter`: number of randomized hyperparameter combinations per candidate model.
- `--cv`: number of stratified cross-validation folds.

The training command creates or updates:

- `artifacts/best_model.joblib`: fitted preprocessing and model pipeline plus threshold and metadata.
- `reports/model_comparison.csv`: cross-validation and held-out test comparison.
- `reports/test_metrics.json`: final held-out test metrics at the tuned threshold.
- `reports/model_metadata.json`: feature list, target mapping, parameters, versions, and run metadata.
- `reports/fairness_audit.csv`: descriptive performance by `Sex` group.
- `reports/figures/`: EDA and model-evaluation plots.

The default search evaluates four model families. Increasing `--n-iter` can improve search coverage but takes longer.

## Reproduce the notebook

Open the notebook from the repository root after placing the CSV at `data/german_credit_data.csv` (or update `DATA_PATH` in the setup cell):

```bash
jupyter lab notebooks/01_credit_risk_analysis.ipynb
```

Run all cells from top to bottom. The notebook repeats training and refreshes the saved artifacts and reports. If the local CSV is missing, the data loader explains how to provide it.

## Make a prediction

The input JSON must contain all model features. Do **not** include `Sex`; the trained model does not use it.

```bash
python -m credit_risk.predict --model artifacts/best_model.joblib --input '{"Age":35,"Job":2,"Housing":"own","Saving accounts":"little","Checking account":"moderate","Credit amount":2500,"Duration":18,"Purpose":"car"}'
```

The output includes the predicted risk class, estimated probability of bad risk, estimated probability of good risk, and the decision threshold used. These probabilities are model estimates, not guaranteed outcomes.

Python usage:

```python
import pandas as pd
from credit_risk.predict import load_model_artifact, predict_applications

model = load_model_artifact("artifacts/best_model.joblib")
application = pd.DataFrame([
    {
        "Age": 35,
        "Job": 2,
        "Housing": "own",
        "Saving accounts": "little",
        "Checking account": "moderate",
        "Credit amount": 2500,
        "Duration": 18,
        "Purpose": "car",
    }
])

print(predict_applications(application, model))
```

## Evaluation protocol

1. Split the complete dataset into 80% training and 20% holdout test data using stratification and a fixed random seed (`42`).
2. Tune each candidate model on the training partition with stratified 5-fold cross-validation. The primary metric is Average Precision (AP), a precision-recall summary, because the positive class is `bad` and the target distribution is imbalanced.
3. Select the candidate with the highest mean cross-validation Average Precision.
4. Generate out-of-fold probabilities for the selected model using training data only. Select the decision threshold that maximizes F2.
5. Evaluate once on the held-out test partition using that threshold.

The test partition is not used to select the model or the threshold. The default probability threshold of 0.50 is also reported in the metadata for comparison.

## Results from the included run

The included model artifact and example reports were generated during development using a local copy of the dataset, with 8 randomized-search iterations per model and 5-fold cross-validation, using the fixed random seed described above. The CSV itself is not distributed in this repository. Re-running the notebook or training script requires you to provide your own authorized local copy.

| Item | Result |
|---|---:|
| Selected model | Random Forest |
| Best mean CV Average Precision | 0.5785 (Dummy prior baseline: 0.3000) |
| Tuned threshold | 0.33 |
| Holdout rows | 200 |
| Holdout ROC-AUC | 0.7932 |
| Holdout Average Precision | 0.6538 |
| Holdout balanced accuracy | 0.7000 |
| Holdout precision for bad risk | 0.4355 |
| Holdout recall for bad risk | 0.9000 |
| Holdout F2 for bad risk | 0.7418 |

At the tuned threshold, the holdout confusion matrix contains 54 true positives, 70 false positives, 70 true negatives, and 6 false negatives. The high recall comes with a substantial false-positive count: 70 good-risk cases in this test sample were classified as bad-risk. The threshold was selected to favour recall through F2, not from a quantified financial-cost function. A real application would require validated cost assumptions, calibration, independent testing, monitoring, and appropriate governance.

### Subgroup audit

The held-out `Sex` subgroup audit is descriptive only. In the included run, the female test subgroup contains 61 records and the male subgroup contains 139 records. The estimated bad-risk recall is 0.950 for female applicants and 0.875 for male applicants; the false-positive rates are 0.561 and 0.475 respectively. These estimates are based on small subgroup samples and should not be treated as proof of fairness or absence of bias.

## Run tests

```bash
pytest
```

The automated tests use a small synthetic fixture and do not require you to add the real dataset to the repository or to GitHub Actions.

## Important limitations

- Only 1,000 observations are available; reported metrics can vary noticeably with a different split.
- The supplied file's source and redistribution licence were not provided.
- The target is a pre-existing label. The model does not establish causal creditworthiness.
- The tuned threshold intentionally prioritizes recall for the bad-risk class, which increases false positives.
- Subgroup metrics are descriptive and have small sample sizes.
- Excluding `Sex` does not by itself remove proxy discrimination or establish legal compliance.
- Do not use this model to approve, reject, price, or otherwise determine real credit applications.
>>>>>>> 9fffdca (Initial commit: Credit Risk Modelling ML Project)
