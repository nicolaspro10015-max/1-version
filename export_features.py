#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
export_features.py

Export match_features from SQLite to Parquet and CSV with basic derived features.
Usage:
  python export_features.py --db dota_hist.db --out data/match_features.parquet --csv data/match_features.csv
Options:
  --limit N       Export only N rows (for quick tests)
  --no-parquet    Do not write Parquet (only CSV)
  --no-csv        Do not write CSV (only Parquet)
"""

import argparse
import sqlite3
import pandas as pd
import numpy as np
from pathlib import Path
import os
import math

def load_df(db_path: str, limit: int = 0) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    try:
        q = "SELECT * FROM match_features"
        if limit and limit > 0:
            q += f" LIMIT {int(limit)}"
        df = pd.read_sql_query(q, conn)
    finally:
        conn.close()
    return df

def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    # start_time -> datetime, hour, weekday
    if 'start_time' in df.columns:
        df['start_time_ts'] = pd.to_datetime(df['start_time'], unit='s', errors='coerce')
        df['hour_of_day'] = df['start_time_ts'].dt.hour
        df['day_of_week'] = df['start_time_ts'].dt.dayofweek
        df['is_weekend'] = df['day_of_week'].isin([5,6]).astype(int)
    else:
        df['hour_of_day'] = np.nan
        df['day_of_week'] = np.nan
        df['is_weekend'] = 0

    # duration transforms
    df['duration_minutes'] = df['duration'] / 60.0
    df['log_duration'] = df['duration'].apply(lambda x: math.log(x + 1) if pd.notnull(x) else np.nan)

    # kills and rates
    df['kill_diff'] = df['radiant_kills'].fillna(0) - df['dire_kills'].fillna(0)
    df['total_kills'] = df['total_kills'].fillna(df['radiant_kills'].fillna(0) + df['dire_kills'].fillna(0))
    df['kill_rate_per_min'] = df.apply(
        lambda r: (r['total_kills'] / (r['duration'] / 60.0)) if pd.notnull(r['total_kills']) and pd.notnull(r['duration']) and r['duration'] > 0 else np.nan,
        axis=1
    )

    # hero_counts present flag
    df['hero_counts_present'] = df['hero_counts'].notnull() & (df['hero_counts'] != '')

    # missingness flags preserved
    if 'duration_missing_before_fill' not in df.columns:
        df['duration_missing_before_fill'] = 0

    # keep only useful columns for modeling by default (but keep raw_json for debugging)
    # user can modify columns_to_keep as needed
    return df

def write_outputs(df: pd.DataFrame, out_parquet: str, out_csv: str, write_parquet: bool, write_csv: bool):
    out_dir = Path(out_parquet).parent if out_parquet else Path(out_csv).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    if write_parquet:
        df.to_parquet(out_parquet, index=False)
        print("Wrote Parquet:", out_parquet)
    if write_csv:
        df.to_csv(out_csv, index=False)
        print("Wrote CSV:", out_csv)

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--db", type=str, default="dota_hist.db", help="Path to sqlite DB")
    p.add_argument("--out", type=str, default="data/match_features.parquet", help="Parquet output path")
    p.add_argument("--csv", type=str, default="data/match_features.csv", help="CSV output path")
    p.add_argument("--limit", type=int, default=0, help="Limit rows for quick test (0 = all)")
    p.add_argument("--no-parquet", action="store_true", help="Do not write Parquet")
    p.add_argument("--no-csv", action="store_true", help="Do not write CSV")
    return p.parse_args()

def main():
    args = parse_args()
    df = load_df(args.db, limit=args.limit)
    print("Loaded rows:", len(df))
    df = add_derived_features(df)
    write_outputs(df, args.out, args.csv, not args.no_parquet, not args.no_csv)

if __name__ == "__main__":
    main()