import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.preprocessing import PolynomialFeatures
import gc
import warnings
warnings.filterwarnings('ignore')

train = pd.read_parquet('train.parquet')
train = train.drop_duplicates().reset_index(drop=True)
y = train['target'].astype(int)

# Polynomial Features
poly = PolynomialFeatures(degree=2, interaction_only=False, include_bias=False)
poly_features = poly.fit_transform(train[['X1', 'X2', 'X3', 'X4', 'X5']])
poly_cols = poly.get_feature_names_out(['X1', 'X2', 'X3', 'X4', 'X5'])
df_poly = pd.DataFrame(poly_features, columns=poly_cols)

# Basic Date
df_poly['Month'] = train['Date'].dt.month
df_poly['Day'] = train['Date'].dt.day
df_poly['DayOfWeek'] = train['Date'].dt.dayofweek

X = df_poly

skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42) # 3 folds for speed
oof_preds = np.zeros(len(X))

scale_pos_weight = np.sqrt((len(y) - sum(y)) / sum(y))

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
    X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
    X_va, y_va = X.iloc[val_idx], y.iloc[val_idx]
    
    model = xgb.XGBClassifier(
        n_estimators=1000, learning_rate=0.05, max_depth=8, 
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight, tree_method='hist',
        random_state=42+fold, early_stopping_rounds=50, n_jobs=-1
    )
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    oof_preds[val_idx] = model.predict_proba(X_va)[:, 1]

best_th = 0.5
best_f1 = 0
for th in np.linspace(0.1, 0.9, 81):
    f1 = f1_score(y, (oof_preds > th).astype(int))
    if f1 > best_f1:
        best_f1 = f1
        best_th = th
print(f"Max F1: {best_f1:.4f} at th: {best_th:.2f}")
