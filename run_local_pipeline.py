import os
import sys
import random
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
import lightgbm as lgb
import xgboost as xgb
import catboost as cb

# 1. Total Reproducibility & Seed Pinning
def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)

seed_everything(seed=42)

# 2. Data Ingestion & Imputation
train_path = 'train.csv' if os.path.exists('train.csv') else 'train_data.csv'
test_path = 'test.csv' if os.path.exists('test.csv') else 'test_data.csv'

if not os.path.exists(train_path):
    raise FileNotFoundError(f"Training dataset '{train_path}' not found.")
if not os.path.exists(test_path):
    raise FileNotFoundError(f"Testing dataset '{test_path}' not found.")

print(f"Loading training data from: {train_path}")
print(f"Loading testing data from: {test_path}")

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

print(f"Loaded Train shape: {train_df.shape}")
print(f"Loaded Test shape: {test_df.shape}")

# Imputation to fix missing values (computed on training set to avoid target/data leakage)
# Median Imputation for Temperature
if 'Temperature' in train_df.columns:
    temp_median = train_df['Temperature'].median()
    train_df['Temperature'] = train_df['Temperature'].fillna(temp_median)
    test_df['Temperature'] = test_df['Temperature'].fillna(temp_median)
    print(f"Imputed Temperature missing values with median: {temp_median:.4f}")

# Mode Imputation for Weather and RoadType
for col in ['Weather', 'RoadType']:
    if col in train_df.columns:
        col_mode = train_df[col].mode()[0] if not train_df[col].mode().empty else 'Sunny'
        train_df[col] = train_df[col].fillna(col_mode)
        test_df[col] = test_df[col].fillna(col_mode)
        print(f"Imputed {col} missing values with mode: {col_mode}")

# 3. Geographic Features (Latitude & Longitude)
def geohash_decode(geohash):
    base32 = '0123456789bcdefghjkmnpqrstuvwxyz'
    dec32 = {c: i for i, c in enumerate(base32)}
    lat_interval = (-90.0, 90.0)
    lon_interval = (-180.0, 180.0)
    is_even = True
    for c in geohash:
        if c not in dec32:
            continue
        val = dec32[c]
        for mask in [16, 8, 4, 2, 1]:
            if is_even:
                mid = (lon_interval[0] + lon_interval[1]) / 2.0
                if val & mask:
                    lon_interval = (mid, lon_interval[1])
                else:
                    lon_interval = (lon_interval[0], mid)
            else:
                mid = (lat_interval[0] + lat_interval[1]) / 2.0
                if val & mask:
                    lat_interval = (mid, lat_interval[1])
                else:
                    lat_interval = (lat_interval[0], mid)
            is_even = not is_even
    lat = (lat_interval[0] + lat_interval[1]) / 2.0
    lon = (lon_interval[0] + lon_interval[1]) / 2.0
    return lat, lon

# Direct check for pre-computed columns with robust fallback decoding
if 'latitude' not in train_df.columns or 'longitude' not in train_df.columns:
    print("latitude/longitude columns not found in train. Decoding on the fly...")
    coords_train = train_df['geohash'].apply(geohash_decode)
    train_df['latitude'] = [c[0] for c in coords_train]
    train_df['longitude'] = [c[1] for c in coords_train]
else:
    print("Directly using pre-computed 'latitude' and 'longitude' columns from training data.")

if 'latitude' not in test_df.columns or 'longitude' not in test_df.columns:
    print("latitude/longitude columns not found in test. Decoding on the fly...")
    coords_test = test_df['geohash'].apply(geohash_decode)
    test_df['latitude'] = [c[0] for c in coords_test]
    test_df['longitude'] = [c[1] for c in coords_test]
else:
    print("Directly using pre-computed 'latitude' and 'longitude' columns from testing data.")

# 4. Simple & Robust Feature Engineering
def feature_engineering(df):
    df_feat = df.copy()
    
    # Time-of-day features
    if 'timestamp' in df_feat.columns:
        try:
            parts = df_feat['timestamp'].astype(str).str.split(':', expand=True)
            if parts.shape[1] >= 2:
                df_feat['hour'] = pd.to_numeric(parts[0], errors='coerce').fillna(0).astype(float)
                df_feat['minute'] = pd.to_numeric(parts[1], errors='coerce').fillna(0).astype(float)
                df_feat['time_in_minutes'] = df_feat['hour'] * 60 + df_feat['minute']
                
                # Cyclical encoding
                df_feat['time_sin'] = np.sin(2 * np.pi * df_feat['time_in_minutes'] / 1440.0)
                df_feat['time_cos'] = np.cos(2 * np.pi * df_feat['time_in_minutes'] / 1440.0)
        except Exception as e:
            print(f"Warning: Failed to extract time features: {e}")
            
    # Weekly patterns
    if 'day' in df_feat.columns:
        try:
            df_feat['day_of_week'] = df_feat['day'] % 7
        except Exception as e:
            print(f"Warning: Failed to extract day features: {e}")
            
    return df_feat

train_df = feature_engineering(train_df)
test_df = feature_engineering(test_df)

# Helper function to map and impute previous day's demand lag feature without data leakage
def map_and_impute_lag(df, df_48, geohash_mean, timestamp_mean, roadtype_mean, global_mean, is_train=True):
    if is_train:
        # Day 49 gets the lag mapped from day 48
        df_49 = df[df['day'] == 49].copy()
        df_49 = df_49.merge(df_48, on=['geohash', 'timestamp'], how='left')
        
        # Day 48 gets NaN for previous day lag (since day 47 is not present)
        df_48_rows = df[df['day'] == 48].copy()
        df_48_rows['demand_prev_day'] = np.nan
        
        df_result = pd.concat([df_48_rows, df_49], ignore_index=True)
    else:
        # For test set (all day 49), map lag directly from day 48
        df_result = df.merge(df_48, on=['geohash', 'timestamp'], how='left')
    
    # Impute missing lag values sequentially to avoid data leakage
    df_result['demand_prev_day'] = df_result['demand_prev_day'].fillna(df_result['geohash'].map(geohash_mean))
    df_result['demand_prev_day'] = df_result['demand_prev_day'].fillna(df_result['timestamp'].map(timestamp_mean))
    df_result['demand_prev_day'] = df_result['demand_prev_day'].fillna(global_mean)
    
    # Add mean demand features as additional signals
    df_result['geohash_mean_demand'] = df_result['geohash'].map(geohash_mean).fillna(global_mean)
    df_result['timestamp_mean_demand'] = df_result['timestamp'].map(timestamp_mean).fillna(global_mean)
    df_result['roadtype_mean_demand'] = df_result['RoadType'].map(roadtype_mean).fillna(global_mean)
    
    return df_result

# 5. Feature Selection
target_col = 'demand'
ignore_cols = ['Index', 'index', target_col]

# Identify categorical columns dynamically
# geohash, timestamp, RoadType, LargeVehicles, Landmarks, Weather
cat_cols = ['geohash', 'timestamp', 'RoadType', 'LargeVehicles', 'Landmarks', 'Weather']

# We will handle CV folds and map lag features inside the loop to ensure zero data leakage
kf = KFold(n_splits=5, shuffle=True, random_state=42)

# Out-of-fold prediction arrays
oof_lgb = np.zeros(len(train_df))
oof_cat = np.zeros(len(train_df))
oof_xgb = np.zeros(len(train_df))

# Test prediction arrays
test_lgb = np.zeros(len(test_df))
test_cat = np.zeros(len(test_df))
test_xgb = np.zeros(len(test_df))

base_seed = 42

for fold, (train_idx, val_idx) in enumerate(kf.split(train_df)):
    print(f"\n========== Training Fold {fold + 1} / 5 ==========")
    
    # Slice train and validation folds
    train_fold = train_df.iloc[train_idx].copy()
    val_fold = train_df.iloc[val_idx].copy()
    test_fold = test_df.copy()
    
    # Compute lag mapping and aggregations strictly on the train fold's day 48 data
    train_48 = train_fold[train_fold['day'] == 48]
    df_48 = train_48[['geohash', 'timestamp', 'demand']].rename(columns={'demand': 'demand_prev_day'})
    
    geohash_mean = df_48.groupby('geohash')['demand_prev_day'].mean()
    timestamp_mean = df_48.groupby('timestamp')['demand_prev_day'].mean()
    roadtype_mean = train_48.groupby('RoadType')['demand'].mean()
    global_mean = df_48['demand_prev_day'].mean()
    
    # Map lag features to all splits
    train_fold = map_and_impute_lag(train_fold, df_48, geohash_mean, timestamp_mean, roadtype_mean, global_mean, is_train=True)
    val_fold = map_and_impute_lag(val_fold, df_48, geohash_mean, timestamp_mean, roadtype_mean, global_mean, is_train=True)
    test_fold = map_and_impute_lag(test_fold, df_48, geohash_mean, timestamp_mean, roadtype_mean, global_mean, is_train=False)
    
    # Separate features and target
    feature_cols = [c for c in train_fold.columns if c not in ignore_cols]
    
    X_train = train_fold[feature_cols].copy()
    y_train = train_fold[target_col].copy()
    
    X_val = val_fold[feature_cols].copy()
    y_val = val_fold[target_col].copy()
    
    X_test = test_fold[feature_cols].copy()
    
    # Cast categorical columns to category type and align categories between splits without generating NaNs
    for col in cat_cols:
        # Fill missing values and convert to string
        tr_val = X_train[col].fillna('missing').astype(str)
        va_val = X_val[col].fillna('missing').astype(str)
        te_val = X_test[col].fillna('missing').astype(str)
        
        # Build category vocabulary from training fold, adding 'unseen'
        vocab = set(tr_val.unique())
        vocab.add('unseen')
        vocab_list = sorted(list(vocab))
        
        # Map unseen values in validation and test to 'unseen'
        va_val = va_val.where(va_val.isin(vocab), 'unseen')
        te_val = te_val.where(te_val.isin(vocab), 'unseen')
        
        # Cast to pandas category with aligned categories
        X_train[col] = pd.Categorical(tr_val, categories=vocab_list)
        X_val[col] = pd.Categorical(va_val, categories=vocab_list)
        X_test[col] = pd.Categorical(te_val, categories=vocab_list)
        
    fold_seed = base_seed + fold
    print(f"Using fold random seed: {fold_seed}")
    
    # --- LightGBM ---
    print("Fitting LightGBMRegressor...")
    lgb_model = lgb.LGBMRegressor(
        random_state=fold_seed,
        deterministic=True,
        force_row_wise=True,
        n_estimators=1000,
        learning_rate=0.05,
        verbose=-1
    )
    lgb_model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
    )
    oof_lgb[val_idx] = lgb_model.predict(X_val)
    test_lgb += lgb_model.predict(X_test) / kf.n_splits
    
    # --- CatBoost ---
    print("Fitting CatBoostRegressor...")
    cat_model = cb.CatBoostRegressor(
        random_seed=fold_seed,
        cat_features=cat_cols,
        iterations=1500,
        learning_rate=0.05,
        early_stopping_rounds=50,
        verbose=0
    )
    cat_model.fit(
        X_train, y_train,
        eval_set=(X_val, y_val),
        use_best_model=True
    )
    oof_cat[val_idx] = cat_model.predict(X_val)
    test_cat += cat_model.predict(X_test) / kf.n_splits
    
    # --- XGBoost ---
    print("Fitting XGBoostRegressor...")
    xgb_model = xgb.XGBRegressor(
        random_state=fold_seed,
        enable_categorical=True,
        tree_method='hist',
        n_estimators=1000,
        learning_rate=0.05,
        early_stopping_rounds=50,
        verbosity=0
    )
    xgb_model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )
    oof_xgb[val_idx] = xgb_model.predict(X_val)
    test_xgb += xgb_model.predict(X_test) / kf.n_splits

print("\n========== Base Model Cross-Validation Results ==========")
print(f"LightGBM Out-of-Fold R2 Score: {r2_score(train_df[target_col], oof_lgb):.5f}")
print(f"CatBoost Out-of-Fold R2 Score: {r2_score(train_df[target_col], oof_cat):.5f}")
print(f"XGBoost  Out-of-Fold R2 Score: {r2_score(train_df[target_col], oof_xgb):.5f}")

# 6. Construct Stacking Meta-Dataset
X_meta = pd.DataFrame({
    'lgb': oof_lgb,
    'cat': oof_cat,
    'xgb': oof_xgb
})

X_test_meta = pd.DataFrame({
    'lgb': test_lgb,
    'cat': test_cat,
    'xgb': test_xgb
})

# 7. Level-1 Meta-Regressor Fit (Ridge)
print("\n========== Fitting Stacking Meta-Regressor (Ridge) ==========")
meta_reg = Ridge(random_state=42)
meta_reg.fit(X_meta, train_df[target_col])

# Evaluate Meta-Regressor R2 on OOF
meta_oof_preds = meta_reg.predict(X_meta)
meta_r2 = r2_score(train_df[target_col], meta_oof_preds)
print(f"Stacked Meta-Regressor Out-of-Fold R2 Score: {meta_r2:.5f}")
print("Meta-Regressor coefficients (weights):", meta_reg.coef_)

# Predict on testing set
final_predictions = meta_reg.predict(X_test_meta)

# 8. Post-processing & Edge-Case Validation
# Clip final predictions to ensure no impossible negative demand values exist
final_predictions = np.clip(final_predictions, 0.0, None)

# Dynamically check if test_df has uppercase 'Index' or lowercase 'index'
test_id_col = 'Index' if 'Index' in test_df.columns else 'index'

# Format the final submission DataFrame with exact sample headers: 'Index' and 'demand'
submission_df = pd.DataFrame({
    'Index': test_df[test_id_col],
    'demand': final_predictions
})

print("\n========== Running Verification Assertions ==========")
# Check exact shape (41778, 2)
expected_shape = (41778, 2)
assert submission_df.shape == expected_shape, f"Assertion Error: Output shape is {submission_df.shape}, expected {expected_shape}."
print(f"✓ Shape Check Passed: Shape is exactly {submission_df.shape}")

# Check that Index values match exactly
assert (submission_df['Index'].values == test_df[test_id_col].values).all(), "Assertion Error: Submission indices do not match test indices exactly."
print("✓ Index Alignment Check Passed")

# Auto-increment filename logic starting at submission_4.csv up to submission_50.csv
sub_num = 4
while os.path.exists(f"submission_{sub_num}.csv") and sub_num <= 50:
    sub_num += 1

output_filename = f"submission_{sub_num}.csv"
submission_df.to_csv(output_filename, index=False)
print(f"✓ Successfully exported verified submission to '{output_filename}'!")
