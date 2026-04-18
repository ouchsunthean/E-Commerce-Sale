from pathlib import Path
import json
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve, classification_report
)
import nbformat as nbf

ROOT = Path('/mnt/data/amazon_ml_project')
DATA_DIR = ROOT / 'data'
FIG_DIR = ROOT / 'figures'
RESULTS_DIR = ROOT / 'results'
NOTEBOOK_DIR = ROOT / 'notebooks'
SRC_DIR = ROOT / 'src'
RAW = Path('/mnt/data/Amazon Sale Report.csv')

for p in [DATA_DIR, FIG_DIR, RESULTS_DIR, NOTEBOOK_DIR, SRC_DIR]:
    p.mkdir(parents=True, exist_ok=True)

# Copy dataset into project package
shutil.copy2(RAW, DATA_DIR / 'Amazon Sale Report.csv')

# -----------------------------
# Load and clean data
# -----------------------------
df = pd.read_csv(RAW, low_memory=False)
df.columns = [c.strip() for c in df.columns]

status = df['Status'].astype(str)
delivered_mask = status.str.contains('Delivered', case=False, na=False)
unsuccessful_mask = status.str.contains('Cancelled|Returned|Returning|Rejected', case=False, na=False)
completed_mask = delivered_mask | unsuccessful_mask

model_df = df.loc[completed_mask].copy()
model_df['Successful_Delivery'] = delivered_mask.loc[completed_mask].astype(int)

parsed_date = pd.to_datetime(model_df['Date'], format='%m-%d-%y', errors='coerce')
model_df['Order_Month'] = parsed_date.dt.month
model_df['Order_Day'] = parsed_date.dt.day
model_df['Order_Weekday'] = parsed_date.dt.day_name()
model_df['Order_Week_Number'] = parsed_date.dt.isocalendar().week.astype(int)

# Feature set restricted to fields available at or near order creation time
feature_cols = [
    'Fulfilment', 'ship-service-level', 'Category', 'Size', 'Amount',
    'ship-state', 'B2B', 'Order_Month', 'Order_Day', 'Order_Weekday'
]
X = model_df[feature_cols].copy()
y = model_df['Successful_Delivery'].copy()

categorical_cols = ['Fulfilment', 'ship-service-level', 'Category', 'Size', 'ship-state', 'B2B', 'Order_Weekday']
numeric_cols = ['Amount', 'Order_Month', 'Order_Day']

linear_preprocess = ColumnTransformer([
    ('num', Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ]), numeric_cols),
    ('cat', Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=100))
    ]), categorical_cols)
])

tree_preprocess = ColumnTransformer([
    ('num', Pipeline([
        ('imputer', SimpleImputer(strategy='median'))
    ]), numeric_cols),
    ('cat', Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('ordinal', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
    ]), categorical_cols)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
# Smaller stratified sample for hyperparameter tuning to keep runtime manageable
if len(X_train) > 15000:
    X_tune, _, y_tune, _ = train_test_split(
        X_train, y_train, train_size=15000, random_state=42, stratify=y_train
    )
else:
    X_tune, y_tune = X_train, y_train
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

models = {
    'Logistic Regression': {
        'preprocess': linear_preprocess,
        'estimator': LogisticRegression(max_iter=1200, solver='liblinear', random_state=42)
    },
    'Decision Tree': {
        'preprocess': tree_preprocess,
        'estimator': DecisionTreeClassifier(random_state=42)
    },
    'Linear SVM': {
        'preprocess': linear_preprocess,
        'estimator': LinearSVC(random_state=42)
    },
    'SGD Classifier': {
        'preprocess': linear_preprocess,
        'estimator': SGDClassifier(loss='log_loss', random_state=42)
    },
}

param_grids = {
    'Logistic Regression': {
        'model__C': [0.5, 1.0],
        'model__class_weight': [None, 'balanced']
    },
    'Decision Tree': {
        'model__max_depth': [8, 10, 12],
        'model__min_samples_leaf': [10, 20],
        'model__criterion': ['gini']
    },
    'Linear SVM': {
        'model__C': [0.5, 1.0],
        'model__class_weight': [None, 'balanced']
    },
    'SGD Classifier': {
        'model__alpha': [1e-4, 1e-3],
        'model__penalty': ['l2', 'l1']
    }
}

# -----------------------------
# EDA stats# -----------------------------
# EDA stats
# -----------------------------
summary = {
    'raw_rows': int(df.shape[0]),
    'raw_columns': int(df.shape[1]),
    'completed_orders_used': int(model_df.shape[0]),
    'delivered_orders': int(y.sum()),
    'unsuccessful_orders': int((1 - y).sum()),
    'delivery_rate': round(float(y.mean()), 4),
    'date_min': str(parsed_date.min().date()),
    'date_max': str(parsed_date.max().date()),
    'missing_amount': int(model_df['Amount'].isna().sum()),
    'top_categories': model_df['Category'].value_counts().head(5).to_dict(),
    'top_states': model_df['ship-state'].fillna('Missing').value_counts().head(8).to_dict(),
}

# -----------------------------
# EDA plots
# -----------------------------
plt.rcParams['figure.dpi'] = 170
plt.rcParams['font.family'] = 'DejaVu Sans'

# 1. Outcome balance
outcome_counts = pd.Series({
    'Delivered': int(y.sum()),
    'Cancelled / Returned': int((1 - y).sum())
})
fig, ax = plt.subplots(figsize=(7.2, 4.6))
outcome_counts.plot(kind='bar', ax=ax)
ax.set_title('Target Balance: Successful vs Unsuccessful Orders')
ax.set_xlabel('Order Outcome')
ax.set_ylabel('Count')
ax.tick_params(axis='x', rotation=0)
for i, v in enumerate(outcome_counts.values):
    ax.text(i, v + 250, f'{v:,}', ha='center', fontsize=9)
fig.tight_layout()
fig.savefig(FIG_DIR / 'target_balance.png', bbox_inches='tight')
plt.close(fig)

# 2. Monthly trend by outcome
trend = model_df.assign(parsed_date=parsed_date)
trend['Outcome_Label'] = np.where(trend['Successful_Delivery'] == 1, 'Delivered', 'Cancelled/Returned')
monthly = trend.groupby([trend['parsed_date'].dt.to_period('M').astype(str), 'Outcome_Label']).size().unstack(fill_value=0)
fig, ax = plt.subplots(figsize=(8.4, 4.8))
monthly.plot(ax=ax, marker='o')
ax.set_title('Monthly Completed Orders by Final Outcome')
ax.set_xlabel('Month')
ax.set_ylabel('Order Count')
ax.tick_params(axis='x', rotation=45)
ax.legend(title='Outcome')
fig.tight_layout()
fig.savefig(FIG_DIR / 'monthly_outcomes.png', bbox_inches='tight')
plt.close(fig)

# 3. Top categories with delivery rate
cat_ct = model_df.groupby('Category').agg(
    Orders=('Successful_Delivery', 'size'),
    Delivery_Rate=('Successful_Delivery', 'mean')
).sort_values('Orders', ascending=False).head(8)
fig, ax1 = plt.subplots(figsize=(8.4, 4.8))
ax1.bar(cat_ct.index, cat_ct['Orders'])
ax1.set_ylabel('Order Count')
ax1.set_title('Top Product Categories and Delivery Success Rate')
ax1.tick_params(axis='x', rotation=30)
ax2 = ax1.twinx()
ax2.plot(cat_ct.index, cat_ct['Delivery_Rate'], marker='o')
ax2.set_ylabel('Delivery Rate')
ax2.set_ylim(0.45, 1.0)
fig.tight_layout()
fig.savefig(FIG_DIR / 'category_summary.png', bbox_inches='tight')
plt.close(fig)

# 4. Top states by order volume with failure rate
state_df = model_df.groupby('ship-state').agg(
    Orders=('Successful_Delivery', 'size'),
    Failure_Rate=('Successful_Delivery', lambda s: 1 - s.mean())
).sort_values('Orders', ascending=False).head(10)
fig, ax = plt.subplots(figsize=(8.4, 4.8))
ax.barh(state_df.index[::-1], state_df['Failure_Rate'][::-1])
ax.set_title('Failure Rate in Top Shipping States')
ax.set_xlabel('Cancelled / Returned Rate')
ax.set_ylabel('State')
fig.tight_layout()
fig.savefig(FIG_DIR / 'state_failure_rate.png', bbox_inches='tight')
plt.close(fig)

# -----------------------------
# Model training and evaluation
# -----------------------------
results = []
best_estimators = {}
classification_reports = {}
roc_curves = {}

for name, config in models.items():
    print(f'Training {name}...', flush=True)
    preprocess = config['preprocess']
    estimator = config['estimator']
    pipe = Pipeline([
        ('preprocess', preprocess),
        ('model', estimator)
    ])
    grid = GridSearchCV(
        pipe,
        param_grid=param_grids[name],
        cv=cv,
        scoring='f1',
        n_jobs=1,
        verbose=0
    )
    grid.fit(X_tune, y_tune)
    best_params = grid.best_params_
    final_pipe = Pipeline([
        ('preprocess', preprocess),
        ('model', estimator)
    ])
    final_pipe.set_params(**best_params)
    final_pipe.fit(X_train, y_train)
    best = final_pipe
    best_estimators[name] = best
    y_pred = best.predict(X_test)
    if hasattr(best.named_steps['model'], 'predict_proba'):
        y_score = best.predict_proba(X_test)[:, 1]
    else:
        y_score = best.decision_function(X_test)

    results.append({
        'Model': name,
        'Best_CV_F1': round(float(grid.best_score_), 4),
        'Accuracy': round(float(accuracy_score(y_test, y_pred)), 4),
        'Precision': round(float(precision_score(y_test, y_pred)), 4),
        'Recall': round(float(recall_score(y_test, y_pred)), 4),
        'F1_Score': round(float(f1_score(y_test, y_pred)), 4),
        'ROC_AUC': round(float(roc_auc_score(y_test, y_score)), 4),
        'Best_Params': json.dumps(grid.best_params_)
    })

    classification_reports[name] = classification_report(y_test, y_pred, output_dict=True)
    fpr, tpr, _ = roc_curve(y_test, y_score)
    roc_curves[name] = {
        'fpr': fpr.tolist(),
        'tpr': tpr.tolist(),
        'auc': round(float(roc_auc_score(y_test, y_score)), 4)
    }

results_df = pd.DataFrame(results).sort_values(['F1_Score', 'ROC_AUC'], ascending=False).reset_index(drop=True)
results_df.to_csv(ROOT / 'model_comparison.csv', index=False)
results_df.to_csv(RESULTS_DIR / 'model_comparison.csv', index=False)

best_model_name = results_df.iloc[0]['Model']
best_model = best_estimators[best_model_name]
summary['best_model'] = best_model_name
summary['best_model_metrics'] = results_df.iloc[0].drop('Best_Params').to_dict()
summary['best_model_params'] = json.loads(results_df.iloc[0]['Best_Params'])

# 5. Comparison chart
plot_df = results_df.copy()
fig, ax = plt.subplots(figsize=(8.6, 4.8))
width = 0.18
x = np.arange(len(plot_df))
for idx, metric in enumerate(['Accuracy', 'Precision', 'Recall', 'F1_Score']):
    ax.bar(x + idx * width, plot_df[metric], width=width, label=metric)
ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(plot_df['Model'], rotation=15)
ax.set_ylim(0.65, 0.95)
ax.set_ylabel('Score')
ax.set_title('Model Comparison on Held-Out Test Set')
ax.legend(ncols=4, fontsize=8)
fig.tight_layout()
fig.savefig(FIG_DIR / 'model_comparison.png', bbox_inches='tight')
plt.close(fig)

# 6. ROC curves
fig, ax = plt.subplots(figsize=(7.2, 5.2))
for name, payload in roc_curves.items():
    ax.plot(payload['fpr'], payload['tpr'], label=f"{name} (AUC={payload['auc']:.3f})")
ax.plot([0, 1], [0, 1], linestyle='--')
ax.set_title('ROC Curve Comparison')
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG_DIR / 'roc_curves.png', bbox_inches='tight')
plt.close(fig)

# 7. Best model confusion matrix
best_pred = best_model.predict(X_test)
cm = confusion_matrix(y_test, best_pred)
fig, ax = plt.subplots(figsize=(5.4, 4.8))
img = ax.imshow(cm)
ax.set_title(f'Confusion Matrix: {best_model_name}')
ax.set_xlabel('Predicted Label')
ax.set_ylabel('True Label')
ax.set_xticks([0, 1])
ax.set_xticklabels(['Unsuccessful', 'Delivered'])
ax.set_yticks([0, 1])
ax.set_yticklabels(['Unsuccessful', 'Delivered'])
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax.text(j, i, f'{cm[i, j]:,}', ha='center', va='center', fontsize=11)
fig.colorbar(img, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout()
fig.savefig(FIG_DIR / 'best_confusion_matrix.png', bbox_inches='tight')
plt.close(fig)

# 8. Feature importance for best model
preprocessor = best_model.named_steps['preprocess']
model = best_model.named_steps['model']
feature_names = preprocessor.get_feature_names_out()
if hasattr(model, 'feature_importances_'):
    raw_importance = model.feature_importances_
else:
    raw_importance = np.abs(model.coef_[0])
importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': raw_importance
}).sort_values('Importance', ascending=False).head(12)
importance_df.to_csv(RESULTS_DIR / 'best_model_feature_importance.csv', index=False)

fig, ax = plt.subplots(figsize=(8.6, 5.2))
ax.barh(importance_df['Feature'][::-1], importance_df['Importance'][::-1])
ax.set_title(f'Top Feature Drivers in {best_model_name}')
ax.set_xlabel('Importance')
fig.tight_layout()
fig.savefig(FIG_DIR / 'feature_importance.png', bbox_inches='tight')
plt.close(fig)

# Save summary and classification reports
with open(RESULTS_DIR / 'summary.json', 'w', encoding='utf-8') as f:
    json.dump(summary, f, indent=2)
with open(RESULTS_DIR / 'classification_reports.json', 'w', encoding='utf-8') as f:
    json.dump(classification_reports, f, indent=2)

# -----------------------------
# README
# -----------------------------
readme = f"""# Amazon Sale Report ML Project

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
- Raw rows: {summary['raw_rows']:,}
- Raw columns: {summary['raw_columns']}
- Modeling rows after filtering to completed outcomes: {summary['completed_orders_used']:,}
- Date range: {summary['date_min']} to {summary['date_max']}

## Target Definition
- **1 = Delivered successfully**
- **0 = Cancelled or returned**

## Features Used
- Fulfilment
- ship-service-level
- Style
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
- **{summary['best_model']}**
- Accuracy: {summary['best_model_metrics']['Accuracy']}
- F1-score: {summary['best_model_metrics']['F1_Score']}
- ROC-AUC: {summary['best_model_metrics']['ROC_AUC']}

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
"""
(ROOT / 'README.md').write_text(readme, encoding='utf-8')

requirements = """pandas
numpy
matplotlib
scikit-learn
jupyter
nbformat
"""
(ROOT / 'requirements.txt').write_text(requirements, encoding='utf-8')

# -----------------------------
# Notebook generation
# -----------------------------
nb = nbf.v4.new_notebook()
nb['cells'] = [
    nbf.v4.new_markdown_cell(
        "# Amazon Sale Report ML Project\n\n"
        "**Goal:** Predict whether a completed Amazon order will be delivered successfully or end as a cancelled/returned order."
    ),
    nbf.v4.new_markdown_cell(
        "## Workflow\n"
        "1. Load and inspect the dataset\n"
        "2. Define the target label\n"
        "3. Perform exploratory data analysis\n"
        "4. Build preprocessing pipelines\n"
        "5. Train and tune multiple ML models\n"
        "6. Compare results and interpret the best model"
    ),
    nbf.v4.new_code_cell(
        "from pathlib import Path\n"
        "import json\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import matplotlib.pyplot as plt\n"
        "from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold\n"
        "from sklearn.compose import ColumnTransformer\n"
        "from sklearn.pipeline import Pipeline\n"
        "from sklearn.impute import SimpleImputer\n"
        "from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder\n"
        "from sklearn.linear_model import LogisticRegression\n"
        "from sklearn.tree import DecisionTreeClassifier\n"
        "from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier\n"
        "from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report\n"
        "ROOT = Path('..').resolve()\n"
        "DATA_PATH = ROOT / 'data' / 'Amazon Sale Report.csv'\n"
        "df = pd.read_csv(DATA_PATH, low_memory=False)\n"
        "df.columns = [c.strip() for c in df.columns]\n"
        "df.head()"
    ),
    nbf.v4.new_code_cell(
        "status = df['Status'].astype(str)\n"
        "delivered_mask = status.str.contains('Delivered', case=False, na=False)\n"
        "unsuccessful_mask = status.str.contains('Cancelled|Returned|Returning|Rejected', case=False, na=False)\n"
        "completed_mask = delivered_mask | unsuccessful_mask\n"
        "model_df = df.loc[completed_mask].copy()\n"
        "model_df['Successful_Delivery'] = delivered_mask.loc[completed_mask].astype(int)\n"
        "parsed_date = pd.to_datetime(model_df['Date'], format='%m-%d-%y', errors='coerce')\n"
        "model_df['Order_Month'] = parsed_date.dt.month\n"
        "model_df['Order_Day'] = parsed_date.dt.day\n"
        "model_df['Order_Weekday'] = parsed_date.dt.day_name()\n"
        "model_df[['Status','Successful_Delivery','Order_Month','Order_Day','Order_Weekday']].head()"
    ),
    nbf.v4.new_code_cell(
        "summary = {\n"
        "    'raw_rows': int(df.shape[0]),\n"
        "    'completed_orders_used': int(model_df.shape[0]),\n"
        "    'delivery_rate': round(float(model_df['Successful_Delivery'].mean()), 4),\n"
        "    'top_categories': model_df['Category'].value_counts().head(5).to_dict()\n"
        "}\n"
        "summary"
    ),
    nbf.v4.new_markdown_cell("## Quick EDA"),
    nbf.v4.new_code_cell(
        "fig, axes = plt.subplots(2, 2, figsize=(14, 10))\n"
        "model_df['Successful_Delivery'].map({1:'Delivered',0:'Cancelled/Returned'}).value_counts().plot(kind='bar', ax=axes[0,0], title='Target Balance')\n"
        "model_df['Category'].value_counts().head(8).plot(kind='bar', ax=axes[0,1], title='Top Categories')\n"
        "model_df['ship-state'].value_counts().head(10).plot(kind='bar', ax=axes[1,0], title='Top States')\n"
        "model_df['Amount'].plot(kind='hist', bins=30, ax=axes[1,1], title='Order Amount Distribution')\n"
        "plt.tight_layout()"
    ),
    nbf.v4.new_markdown_cell("## Modeling"),
    nbf.v4.new_code_cell(
        "feature_cols = ['Fulfilment','ship-service-level','Category','Size','Amount','ship-state','B2B','Order_Month','Order_Day','Order_Weekday']\n"
        "categorical_cols = ['Fulfilment','ship-service-level','Category','Size','ship-state','B2B','Order_Weekday']\n"
        "numeric_cols = ['Amount','Order_Month','Order_Day']\n"
        "X = model_df[feature_cols]\n"
        "y = model_df['Successful_Delivery']\n"
        "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)\n"
        "preprocess = ColumnTransformer([\n"
        "    ('num', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]), numeric_cols),\n"
        "    ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=100))]), categorical_cols)\n"
        "])\n"
        "cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)"
    ),
    nbf.v4.new_code_cell(
        "models = {\n"
        "    'Logistic Regression': LogisticRegression(max_iter=1200, solver='liblinear', random_state=42),\n"
        "    'Decision Tree': DecisionTreeClassifier(random_state=42),\n"
        "    'Random Forest': RandomForestClassifier(random_state=42, n_jobs=-1),\n"
        "    'Extra Trees': ExtraTreesClassifier(random_state=42, n_jobs=-1)\n"
        "}\n"
        "param_grids = {\n"
        "    'Logistic Regression': {'model__C':[0.5,1.0,2.0], 'model__class_weight':[None,'balanced']},\n"
        "    'Decision Tree': {'model__max_depth':[6,10,14,18], 'model__min_samples_leaf':[10,20], 'model__criterion':['gini','entropy']},\n"
        "    'Random Forest': {'model__n_estimators':[150,250], 'model__max_depth':[12,18], 'model__min_samples_leaf':[5,10], 'model__class_weight':[None,'balanced_subsample']},\n"
        "    'Extra Trees': {'model__n_estimators':[150,250], 'model__max_depth':[12,18], 'model__min_samples_leaf':[5,10], 'model__class_weight':[None,'balanced']}\n"
        "}\n"
        "results = []\n"
        "for name, model in models.items():\n"
        "    pipe = Pipeline([('preprocess', preprocess), ('model', model)])\n"
        "    grid = GridSearchCV(pipe, param_grid=param_grids[name], cv=cv, scoring='f1', n_jobs=1)\n"
        "    grid.fit(X_train, y_train)\n"
        "    pred = grid.best_estimator_.predict(X_test)\n"
        "    prob = grid.best_estimator_.predict_proba(X_test)[:,1]\n"
        "    results.append({\n"
        "        'Model': name,\n"
        "        'Accuracy': accuracy_score(y_test, pred),\n"
        "        'Precision': precision_score(y_test, pred),\n"
        "        'Recall': recall_score(y_test, pred),\n"
        "        'F1': f1_score(y_test, pred),\n"
        "        'ROC_AUC': roc_auc_score(y_test, prob),\n"
        "        'Best Params': grid.best_params_\n"
        "    })\n"
        "results_df = pd.DataFrame(results).sort_values('F1', ascending=False)\n"
        "results_df"
    ),
    nbf.v4.new_markdown_cell(
        f"## Final Result\n\n"
        f"The best-performing model in this build is **{summary['best_model']}** with test accuracy **{summary['best_model_metrics']['Accuracy']}**, "
        f"F1-score **{summary['best_model_metrics']['F1_Score']}**, and ROC-AUC **{summary['best_model_metrics']['ROC_AUC']}**."
    )
]
nb['metadata']['kernelspec'] = {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
with open(NOTEBOOK_DIR / 'amazon_ml_project.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print('Project artifacts created in', ROOT)
print(results_df.to_string(index=False))
