import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

train = pd.read_parquet('train.parquet')
train = train.drop_duplicates(subset=['Date', 'X1', 'X2', 'X3', 'X4', 'X5']).reset_index(drop=True)
y_true = train['target'].astype(int).values

lgb_oof = np.load('lgb_oof.npy')
xgb_oof = np.load('xgb_oof.npy')
cb_oof = np.load('cb_oof.npy')

def find_best_threshold(y_true, oof_preds):
    thresholds = np.linspace(0.01, 0.99, 100)
    best_threshold = 0
    best_f1 = 0
    
    for th in thresholds:
        preds = (oof_preds > th).astype(int)
        f1 = f1_score(y_true, preds)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = th
            
    return best_threshold, best_f1

print("--- Threshold Optimization ---")
th_lgb, f1_lgb = find_best_threshold(y_true, lgb_oof)
print(f"LightGBM -> Best Threshold: {th_lgb:.2f}, Max F1: {f1_lgb:.4f}")

th_xgb, f1_xgb = find_best_threshold(y_true, xgb_oof)
print(f"XGBoost  -> Best Threshold: {th_xgb:.2f}, Max F1: {f1_xgb:.4f}")

th_cb, f1_cb = find_best_threshold(y_true, cb_oof)
print(f"CatBoost -> Best Threshold: {th_cb:.2f}, Max F1: {f1_cb:.4f}")

# Ensembling: Simple Mean Blending
print("\n--- Ensembling Evaluation ---")
mean_blend = (lgb_oof + xgb_oof + cb_oof) / 3
th_mean, f1_mean = find_best_threshold(y_true, mean_blend)
print(f"Mean Blend -> Best Threshold: {th_mean:.2f}, Max F1: {f1_mean:.4f}")

# Ensembling: Weighted Blending Search
best_w = None
best_w_f1 = 0
best_w_th = 0
for w1 in np.linspace(0, 1, 11):
    for w2 in np.linspace(0, 1-w1, 11):
        w3 = 1.0 - w1 - w2
        if w3 < 0: continue
        blend = w1*lgb_oof + w2*xgb_oof + w3*cb_oof
        th, f1 = find_best_threshold(y_true, blend)
        if f1 > best_w_f1:
            best_w_f1 = f1
            best_w_th = th
            best_w = (w1, w2, w3)

print(f"Weighted Blend (LGB:{best_w[0]:.2f}, XGB:{best_w[1]:.2f}, CB:{best_w[2]:.2f}) -> Max F1: {best_w_f1:.4f} at Th: {best_w_th:.2f}")

