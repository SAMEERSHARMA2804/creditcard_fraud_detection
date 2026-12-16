# Credit Card Fraud Detection — Notebook Project

A Jupyter Notebook exploring binary credit-card transaction classification using the anonymized feature columns in a commonly used credit-card fraud dataset.

## What the notebook covers

- Loads transaction records with **Time**, **V1–V28**, **Amount**, and **Class** columns.
- Scales the transaction amount and removes duplicate rows.
- Explores class imbalance.
- Compares Logistic Regression and Decision Tree classifiers.
- Experiments with random undersampling and SMOTE oversampling.
- Reports accuracy, precision, recall, and F1 score.
- Fits a Decision Tree on the SMOTE-resampled data and saves it as **credit_card_model.pkl**.

## Dataset

The notebook expects a file named **creditcard.csv** in the working directory. That source CSV is not included in this repository. Obtain the dataset from a legitimate source and comply with its licence and usage conditions before running the notebook.

## Run the notebook

    git clone https://github.com/SAMEERSHARMA2804/creditcard_fraud_detection.git
    cd creditcard_fraud_detection
    python -m venv .venv

Activate the environment:

**Windows PowerShell**
    .venv\Scripts\Activate.ps1

**macOS / Linux**
    source .venv/bin/activate

Install the notebook dependencies (pandas, NumPy, scikit-learn, imbalanced-learn, joblib, seaborn, and Matplotlib), then open **Credit Card Fraud Detection.ipynb** in Jupyter.

## Important evaluation note

The notebook applies SMOTE to the full feature matrix before creating the train/test split in its oversampling experiment. This can cause data leakage and make the reported test metrics overly optimistic. For a reliable evaluation, split the original data first, apply scaling and resampling only to the training partition (preferably inside an imbalanced-learn pipeline), and evaluate once on the untouched test set.

Fraud datasets are highly imbalanced, so accuracy alone is not sufficient. Review precision, recall, F1, the confusion matrix, and the precision-recall curve.

## Model artifact

The repository includes a serialized Decision Tree model. The notebook's final model is trained on resampled data; verify its preprocessing and feature order before attempting to use the artifact for predictions.

> This is an educational project, not a production fraud-detection service. It should not be used to approve, decline, or investigate real transactions.