# Amazon Sale Report ML Project

## Project Title
Predicting Successful Delivery for Completed Amazon Orders

## Problem Statement
This project formulates a **binary classification** problem: predict whether a completed order will end in a **successful delivery** or an **unsuccessful outcome** (cancelled or returned). Unresolved in-transit/pending orders were excluded so the target reflects final business outcomes.

## Why this problem works well
- It is a realistic ecommerce operations problem.
- It supports meaningful comparison across multiple machine learning algorithms.
- It avoids trivial targets such as direct revenue calculations.

## Dataset
- File: `data/Amazon Sale Report.csv`
- Raw rows: 128,975
- Raw columns: 24
- Modeling rows after filtering to completed outcomes: 49,210
- Date range: 2022-03-31 to 2022-06-29

## Target Definition
- **1 = Delivered successfully**
- **0 = Cancelled or returned**

## Features Used
- Fulfilment
- ship-service-level
- Category
- Size
- Amount
- ship-state
- B2B
- Order_Month
- Order_Day
- Order_Weekday

Fields such as `Status`, `Courier Status`, `Order ID`, and other post-outcome identifiers were excluded to reduce target leakage.

## Algorithms Compared
1. Logistic Regression
2. Decision Tree
3. Linear SVM
4. SGD Classifier

## Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

## Best Model
- **Decision Tree**
- Accuracy: 0.8821
- F1-score: 0.9069
- ROC-AUC: 0.902

## Repository Structure
```
amazon_ml_project/
|-- data/
|   |-- Amazon Sale Report.csv
|-- figures/
|   |-- target_balance.png
|   |-- monthly_outcomes.png
|   |-- category_summary.png
|   |-- state_failure_rate.png
|   |-- model_comparison.png
|   |-- best_confusion_matrix.png
|   |-- roc_curves.png
|   |-- feature_importance.png
|-- notebooks/
|   |-- amazon_ml_project.ipynb
|-- results/
|   |-- model_comparison.csv
|   |-- best_model_feature_importance.csv
|   |-- summary.json
|   |-- classification_reports.json
|-- src/
|   |-- analyze_and_build.py
|-- model_comparison.csv
|-- README.md
|-- requirements.txt
```

## How to Run
```bash
pip install -r requirements.txt
python src/analyze_and_build.py
```

## Team Contribution Template
Fill this section with your real team member names before submission.

- Student A: Logistic Regression
- Student B: Decision Tree
- Student C: Linear SVM / SGD Classifier

## Submission Tips
- Push code incrementally so your GitHub commit history shows individual work.
- Add your final slides and speaking notes before submission.
- If your instructor asks for stricter individual ownership, split each model into separate notebooks or scripts.
