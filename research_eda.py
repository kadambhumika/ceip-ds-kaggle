import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

print("Loading Data...")
train = pd.read_parquet('train.parquet')
test = pd.read_parquet('test.parquet')

print(f"Train shape: {train.shape}")
print(f"Test shape: {test.shape}")

print("\n--- Missing Values ---")
print("Train:\n", train.isnull().sum())
print("Test:\n", test.isnull().sum())

print("\n--- Duplicate Rows ---")
print(f"Train duplicates: {train.duplicated().sum()}")
print(f"Test duplicates: {test.duplicated().sum()}")

print("\n--- Date Patterns ---")
print(f"Train Date Range: {train['Date'].min()} to {train['Date'].max()}")
print(f"Test Date Range: {test['Date'].min()} to {test['Date'].max()}")

print("\n--- Target Distribution (Train) ---")
print(train['target'].value_counts(normalize=True))

print("\n--- Adversarial Validation ---")
# Combine train and test to predict 'is_test'
train_adv = train.drop(columns=['target']).copy()
train_adv['is_test'] = 0
test_adv = test.copy()
test_adv['is_test'] = 1

adv_data = pd.concat([train_adv, test_adv], axis=0).reset_index(drop=True)
adv_data['Date_int'] = adv_data['Date'].astype(int) / 10**9 # Convert datetime to numeric
features = ['X1', 'X2', 'X3', 'X4', 'X5', 'Date_int']

X = adv_data[features]
y = adv_data['is_test']

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
auc_scores = []
feature_importances = np.zeros(len(features))

for train_idx, val_idx in skf.split(X, y):
    X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
    y_tr, y_va = y.iloc[train_idx], y.iloc[val_idx]
    
    model = lgb.LGBMClassifier(n_estimators=100, random_state=42, n_jobs=-1, verbose=-1)
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)])
    
    preds = model.predict_proba(X_va)[:, 1]
    auc = roc_auc_score(y_va, preds)
    auc_scores.append(auc)
    feature_importances += model.feature_importances_ / 5

print(f"Adversarial Validation AUC: {np.mean(auc_scores):.4f}")
print("Feature Importances for is_test:")
for name, imp in zip(features, feature_importances):
    print(f"{name}: {imp:.1f}")

if np.mean(auc_scores) > 0.6:
    print("\nWARNING: Significant train/test shift detected. Temporal validation is mandatory.")
else:
    print("\nTrain and Test distributions are similar. StratifiedKFold is safe.")
