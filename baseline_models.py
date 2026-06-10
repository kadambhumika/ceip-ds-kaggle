import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
import time
import warnings
warnings.filterwarnings('ignore')

print("Loading data...")
train = pd.read_parquet('train.parquet')
test = pd.read_parquet('test.parquet')

# 1. Handle Duplicates
initial_len = len(train)
train = train.drop_duplicates(subset=['Date', 'X1', 'X2', 'X3', 'X4', 'X5']).reset_index(drop=True)
print(f"Dropped {initial_len - len(train)} duplicate rows from train.")

# 2. Feature Engineering (Basic Date features for baselines)
def preprocess(df):
    df = df.copy()
    df['Date'] = pd.to_datetime(df['Date'])
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Day'] = df['Date'].dt.day
    df['DayOfWeek'] = df['Date'].dt.dayofweek
    df['IsWeekend'] = df['DayOfWeek'].apply(lambda x: 1 if x >= 5 else 0)
    df = df.drop(columns=['Date'])
    return df

X = preprocess(train.drop(columns=['target']))
y = train['target'].astype(int)

test_id = test['ID']
X_test = preprocess(test.drop(columns=['ID']))

features = [c for c in X.columns]
print(f"Features: {features}")

# 3. Validation Strategy
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def evaluate_model(model_name, model_fn):
    print(f"\n--- Training {model_name} ---")
    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))
    
    cv_f1, cv_prec, cv_rec, cv_acc = [], [], [], []
    
    start_time = time.time()
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
        X_va, y_va = X.iloc[val_idx], y.iloc[val_idx]
        
        model = model_fn(fold)
        
        if model_name == 'LightGBM':
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(50, verbose=False)])
            preds = model.predict_proba(X_va)[:, 1]
        elif model_name == 'XGBoost':
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
            preds = model.predict_proba(X_va)[:, 1]
        elif model_name == 'CatBoost':
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
            preds = model.predict_proba(X_va)[:, 1]
            
        oof_preds[val_idx] = preds
        
        # Hard predictions at 0.5 threshold for basic evaluation
        hard_preds = (preds > 0.5).astype(int)
        
        cv_f1.append(f1_score(y_va, hard_preds))
        cv_prec.append(precision_score(y_va, hard_preds, zero_division=0))
        cv_rec.append(recall_score(y_va, hard_preds))
        cv_acc.append(accuracy_score(y_va, hard_preds))
        
    elapsed = time.time() - start_time
    
    print(f"{model_name} Results (5 Folds, Threshold=0.5):")
    print(f"F1 Score : {np.mean(cv_f1):.4f}")
    print(f"Precision: {np.mean(cv_prec):.4f}")
    print(f"Recall   : {np.mean(cv_rec):.4f}")
    print(f"Accuracy : {np.mean(cv_acc):.4f}")
    print(f"Time     : {elapsed:.1f} seconds")
    
    return oof_preds

# Scale pos weight for highly imbalanced data (heuristic: sqrt of ratio to balance precision/recall)
scale_pos_weight = np.sqrt((len(y) - sum(y)) / sum(y))
print(f"Using scale_pos_weight: {scale_pos_weight:.2f}")

lgb_fn = lambda fold: lgb.LGBMClassifier(n_estimators=500, random_state=42+fold, scale_pos_weight=scale_pos_weight, n_jobs=-1, verbose=-1)
xgb_fn = lambda fold: xgb.XGBClassifier(n_estimators=500, random_state=42+fold, scale_pos_weight=scale_pos_weight, early_stopping_rounds=50, n_jobs=-1, tree_method='hist')
cb_fn = lambda fold: CatBoostClassifier(iterations=500, random_state=42+fold, auto_class_weights='SqrtBalanced', early_stopping_rounds=50, thread_count=-1, verbose=False)

lgb_oof = evaluate_model('LightGBM', lgb_fn)
xgb_oof = evaluate_model('XGBoost', xgb_fn)
cb_oof = evaluate_model('CatBoost', cb_fn)

# Save OOF for ensembling later
np.save('lgb_oof.npy', lgb_oof)
np.save('xgb_oof.npy', xgb_oof)
np.save('cb_oof.npy', cb_oof)
