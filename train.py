#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train.py

Train a LightGBM baseline on exported match_features (Parquet preferred, CSV fallback).

Usage:
  python train.py --data data/match_features.parquet
  python train.py --data data/match_features.csv

If --data is omitted the script will try data/match_features.parquet then data/match_features.csv.
"""

import argparse
import pathlib
import joblib
import numpy as np
import pandas as pd
import os
import sys
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score

# dependency guard: clear message if required packages are missing
try:
    import lightgbm as lgb
except Exception as e:
    print("Missing dependency or import error:", e)
    print("Install required packages, e.g.:")
    print("  pip install pandas numpy scikit-learn lightgbm joblib pyarrow")
    raise

def load_data(path: str, limit: int = 0):
    """
    Load data from Parquet or CSV. If path is a file it will be used directly.
    If path is a directory or omitted, try default parquet then csv.
    """
    # If explicit path provided and exists, try to read it according to extension
    if path:
        p = pathlib.Path(path)
        if p.exists():
            if p.suffix.lower() in (".parquet", ".pq"):
                return pd.read_parquet(str(p))
            if p.suffix.lower() in (".csv", ".txt"):
                return pd.read_csv(str(p))
            # unknown extension: try parquet then csv
            try:
                return pd.read_parquet(str(p))
            except Exception:
                return pd.read_csv(str(p))
        else:
            # path does not exist: try fallback defaults below
            print(f"Provided data path not found: {path}")

    # fallback default locations
    defaults = ["data/match_features.parquet", "data/match_features.pq", "data/match_features.csv"]
    for d in defaults:
        if pathlib.Path(d).exists():
            print("Auto-detected data file:", d)
            if d.endswith((".parquet", ".pq")):
                return pd.read_parquet(d)
            else:
                return pd.read_csv(d)

    raise FileNotFoundError("No data file found. Provide --data pointing to a Parquet or CSV file.")

def prepare_features(df: pd.DataFrame):
    # Basic cleaning and feature engineering
    df = df.copy()
    if 'radiant_win' not in df.columns:
        raise ValueError("Target column 'radiant_win' not found in dataframe")

    df = df[df['radiant_win'].notnull()]

    df['duration'] = df.get('duration').fillna(-1).astype(float) if 'duration' in df.columns else -1.0
    df['duration_minutes'] = df['duration'] / 60.0
    df['log_duration'] = np.log1p(np.clip(df['duration'], a_min=0, a_max=None))

    df['radiant_kills'] = df.get('radiant_kills', 0).fillna(0).astype(int)
    df['dire_kills'] = df.get('dire_kills', 0).fillna(0).astype(int)
    if 'total_kills' in df.columns:
        df['total_kills'] = df['total_kills'].fillna(df['radiant_kills'] + df['dire_kills']).astype(float)
    else:
        df['total_kills'] = (df['radiant_kills'] + df['dire_kills']).astype(float)

    df['kill_rate_per_min'] = df.apply(
        lambda r: (r['total_kills'] / (r['duration'] / 60.0)) if r['duration'] > 0 else 0.0,
        axis=1
    )

    df['avg_level'] = df.get('avg_level', -1).fillna(-1).astype(float)

    if 'start_time' in df.columns:
        df['start_time_ts'] = pd.to_datetime(df['start_time'], unit='s', errors='coerce')
        df['hour_of_day'] = df['start_time_ts'].dt.hour.fillna(-1).astype(int)
        df['day_of_week'] = df['start_time_ts'].dt.dayofweek.fillna(-1).astype(int)
    else:
        df['hour_of_day'] = -1
        df['day_of_week'] = -1

    if 'duration_missing_before_fill' in df.columns:
        df['duration_missing_before_fill'] = df['duration_missing_before_fill'].fillna(0).astype(int)
    else:
        df['duration_missing_before_fill'] = (df['duration'] < 0).astype(int)

    df['hero_counts_present'] = df.get('hero_counts').notnull().astype(int) if 'hero_counts' in df.columns else 0

    features = [
        'duration', 'duration_minutes', 'log_duration',
        'radiant_kills', 'dire_kills', 'total_kills', 'kill_rate_per_min',
        'avg_level', 'hour_of_day', 'day_of_week',
        'duration_missing_before_fill', 'hero_counts_present'
    ]
    features = [f for f in features if f in df.columns or f in ('duration','duration_minutes','log_duration','kill_rate_per_min','duration_missing_before_fill','hero_counts_present')]
    X = df[features].fillna(0)
    y = df['radiant_win'].astype(int)
    meta = df[['match_id']] if 'match_id' in df.columns else None
    return X, y, features, meta

def time_split(df: pd.DataFrame, val_size: float, test_size: float, seed: int):
    if 'start_time' not in df.columns or df['start_time'].isnull().all():
        train_val, test = train_test_split(df, test_size=test_size, random_state=seed, stratify=df['radiant_win'])
        train, val = train_test_split(train_val, test_size=val_size/(1.0-test_size), random_state=seed, stratify=train_val['radiant_win'])
        return train, val, test
    df_sorted = df.sort_values('start_time')
    n = len(df_sorted)
    n_test = int(n * test_size)
    n_val = int(n * val_size)
    test = df_sorted.iloc[-n_test:] if n_test > 0 else df_sorted.iloc[0:0]
    val = df_sorted.iloc[-(n_test + n_val):-n_test] if n_val > 0 else df_sorted.iloc[0:0]
    train = df_sorted.iloc[:n - n_test - n_val]
    return train, val, test

def train_lgb(X_train, y_train, X_val, y_val, params, num_boost_round=1000, early_stopping_rounds=50):
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    model = lgb.train(
        params,
        train_data,
        num_boost_round=num_boost_round,
        valid_sets=[train_data, val_data],
        valid_names=['train','valid'],
        early_stopping_rounds=early_stopping_rounds,
        verbose_eval=50
    )
    return model

def evaluate(model, X, y):
    preds = model.predict(X, num_iteration=model.best_iteration)
    preds_bin = (preds >= 0.5).astype(int)
    auc = roc_auc_score(y, preds) if len(np.unique(y)) > 1 else float('nan')
    acc = accuracy_score(y, preds_bin)
    prec = precision_score(y, preds_bin, zero_division=0)
    rec = recall_score(y, preds_bin, zero_division=0)
    return {'auc': auc, 'accuracy': acc, 'precision': prec, 'recall': rec}

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--data",
        type=str,
        default="",
        help="Path to Parquet or CSV file. If omitted the script will try data/match_features.parquet then data/match_features.csv"
    )
    p.add_argument("--out", type=str, default="models/baseline.txt", help="Output model path")
    p.add_argument("--feat-out", type=str, default="models/feature_importance.csv", help="Feature importance CSV")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-size", type=float, default=0.15)
    p.add_argument("--test-size", type=float, default=0.15)
    p.add_argument("--limit", type=int, default=0, help="Limit rows for quick test")
    return p.parse_args()

def main():
    args = parse_args()
    pathlib.Path("models").mkdir(parents=True, exist_ok=True)

    df = load_data(args.data)
    if args.limit and args.limit > 0:
        df = df.head(args.limit)
    print("Loaded rows:", len(df))

    train_df, val_df, test_df = time_split(df, args.val_size, args.test_size, args.seed)
    print("Split sizes: train=%d val=%d test=%d" % (len(train_df), len(val_df), len(test_df)))

    X_train, y_train, features, _ = prepare_features(train_df)
    X_val, y_val, _, _ = prepare_features(val_df)
    X_test, y_test, _, _ = prepare_features(test_df)

    params = {
        'objective': 'binary',
        'metric': 'auc',
        'verbosity': -1,
        'boosting_type': 'gbdt',
        'seed': args.seed,
        'learning_rate': 0.05,
        'num_leaves': 31,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5
    }

    model = train_lgb(X_train, y_train, X_val, y_val, params)

    print("Validation evaluation:")
    val_metrics = evaluate(model, X_val, y_val)
    for k, v in val_metrics.items():
        print(f"  {k}: {v:.4f}")

    print("Test evaluation:")
    test_metrics = evaluate(model, X_test, y_test)
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.4f}")

    fi = pd.DataFrame({
        'feature': features,
        'importance': model.feature_importance(importance_type='gain')
    }).sort_values('importance', ascending=False)
    fi.to_csv(args.feat_out, index=False)
    print("Saved feature importance to", args.feat_out)

    model.save_model(args.out)
    joblib.dump({'features': features}, "models/metadata.joblib")
    print("Saved model to", args.out)

if __name__ == "__main__":
    main()
