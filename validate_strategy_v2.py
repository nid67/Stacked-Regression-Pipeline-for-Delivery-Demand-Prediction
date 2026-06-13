import pandas as pd
import numpy as np
import os
import random
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
from sklearn.linear_model import Ridge
import lightgbm as lgb
import xgboost as xgb
import catboost as cb

def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)

seed_everything(42)

# Load data
train_df = pd.read_csv("train_data_latlon.csv")

# Feature engineering
def feature_engineering(df):
    df_feat = df.copy()
    if 'timestamp' in df_feat.columns:
        parts = df_feat['timestamp'].astype(str).str.split(':', expand=True)
        df_feat['hour'] = pd.to_numeric(parts[0], errors='coerce').fillna(0).astype(float)
        df_feat['minute'] = pd.to_numeric(parts[1], errors='coerce').fillna(0).astype(float)
        df_feat['time_in_minutes'] = df_feat['hour'] * 60 + df_feat['minute']
        df_feat['time_sin'] = np.sin(2 * np.pi * df_feat['time_in_minutes'] / 1440.0)
        df_feat['time_cos'] = np.cos(2 * np.pi * df_feat['time_in_minutes'] / 1440.0)
    if 'day' in df_feat.columns:
        df_feat['day_of_week'] = df_feat['day'] % 7
    return df_feat

train_df = feature_engineering(train_df)

# Separate into day 48 and day 49
df_48 = train_df[train_df['day'] == 48].copy()
df_49 = train_df[train_df['day'] == 49].copy()

# Map geohash and timestamp to day 48 demand
lag_map = df_48.set_index(['geohash', 'timestamp'])['demand'].to_dict()
df_49['demand_lag_24h'] = df_49.set_index(['geohash', 'timestamp']).index.map(lag_map)

# Compute Target Encoding for geohash on day 48
kf = KFold(n_splits=5, shuffle=True, random_state=42)

df_48['geohash_mean'] = np.nan
global_mean = df_48['demand'].mean()

# Out-of-fold target encoding for Day 48
for train_idx, val_idx in kf.split(df_48):
    fold_train = df_48.iloc[train_idx]
    mean_map = fold_train.groupby('geohash')['demand'].mean()
    df_48.iloc[val_idx, df_48.columns.get_loc('geohash_mean')] = df_48.iloc[val_idx]['geohash'].map(mean_map)

# Impute missing with global mean
df_48['geohash_mean'] = df_48['geohash_mean'].fillna(global_mean)

# For Day 49, use the full Day 48 mean map
full_mean_map = df_48.groupby('geohash')['demand'].mean()
df_49['geohash_mean'] = df_49['geohash'].map(full_mean_map).fillna(global_mean)

# Prepare features
features = [
    'latitude', 'longitude', 'hour', 'minute', 'time_in_minutes',
    'time_sin', 'time_cos', 'RoadType', 'NumberofLanes', 'LargeVehicles',
    'Landmarks', 'Temperature', 'Weather', 'geohash_mean', 'geohash'
]

# Convert categorical to category type
cat_cols = ['RoadType', 'LargeVehicles', 'Landmarks', 'Weather', 'geohash']
for col in cat_cols:
    df_48[col] = df_48[col].astype('category')
    df_49[col] = pd.Categorical(df_49[col], categories=df_48[col].cat.categories)

X_48 = df_48[features].copy()
y_48 = df_48['demand'].copy()

X_49 = df_49[features].copy()
y_49 = df_49['demand'].copy()

oof_lgb = np.zeros(len(df_48))
oof_cat = np.zeros(len(df_48))
oof_xgb = np.zeros(len(df_48))

preds_lgb_49 = np.zeros(len(df_49))
preds_cat_49 = np.zeros(len(df_49))
preds_xgb_49 = np.zeros(len(df_49))

for fold, (train_idx, val_idx) in enumerate(kf.split(X_48, y_48)):
    print(f"--- Fold {fold+1} ---")
    X_train, y_train = X_48.iloc[train_idx], y_48.iloc[train_idx]
    X_val, y_val = X_48.iloc[val_idx], y_48.iloc[val_idx]
    
    # LGBM
    model_lgb = lgb.LGBMRegressor(random_state=42+fold, deterministic=True, force_row_wise=True, verbose=-1)
    model_lgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(50, verbose=False)])
    oof_lgb[val_idx] = model_lgb.predict(X_val)
    preds_lgb_49 += model_lgb.predict(X_49) / 5
    
    # CatBoost
    model_cat = cb.CatBoostRegressor(random_seed=42+fold, cat_features=cat_cols, verbose=0, iterations=1000)
    model_cat.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=50)
    oof_cat[val_idx] = model_cat.predict(X_val)
    preds_cat_49 += model_cat.predict(X_49) / 5
    
    # XGBoost
    model_xgb = xgb.XGBRegressor(random_state=42+fold, enable_categorical=True, tree_method='hist', verbosity=0)
    model_xgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    oof_xgb[val_idx] = model_xgb.predict(X_val)
    preds_xgb_49 += model_xgb.predict(X_49) / 5

print("\n--- Day 48 OOF R2 Scores ---")
print(f"LGBM: {r2_score(y_48, oof_lgb):.5f}")
print(f"CatBoost: {r2_score(y_48, oof_cat):.5f}")
print(f"XGBoost: {r2_score(y_48, oof_xgb):.5f}")

print("\n--- Day 49 Validation R2 Scores (Base Models) ---")
print(f"LGBM: {r2_score(y_49, preds_lgb_49):.5f}")
print(f"CatBoost: {r2_score(y_49, preds_cat_49):.5f}")
print(f"XGBoost: {r2_score(y_49, preds_xgb_49):.5f}")

blend_preds_49 = (preds_lgb_49 + preds_cat_49 + preds_xgb_49) / 3
print(f"Simple Blend: {r2_score(y_49, blend_preds_49):.5f}")

df_49['demand_lag_24h_imputed'] = df_49['demand_lag_24h'].fillna(pd.Series(blend_preds_49, index=df_49.index))

print("\n--- Ridge Regressor on Day 49 ---")
meta_X = pd.DataFrame({
    'lgb': preds_lgb_49,
    'cat': preds_cat_49,
    'xgb': preds_xgb_49,
    'lag': df_49['demand_lag_24h_imputed']
})
meta_model = Ridge()
meta_model.fit(meta_X, y_49)
meta_preds = meta_model.predict(meta_X)
print(f"Ridge Meta-Model R2 = {r2_score(y_49, meta_preds):.5f}")
print("Coefficients:", meta_model.coef_)
print("Intercept:", meta_model.intercept_)
