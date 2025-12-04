#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Patched ETL: auto-detect raw JSON column or fallback to structured columns.
Save as etl_extract_features_patched.py and run like:
  python etl_extract_features_patched.py --db dota_hist.db --limit 200 --batch-size 100 --drop-indexes
"""

import sqlite3
import json
import argparse
import logging
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("etl_patch")

# Candidate names for JSON column
JSON_CANDIDATES = ("raw_json", "raw", "json", "match_json", "payload", "data")

# Table creation SQL (unchanged)
CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS match_features (
  match_id INTEGER PRIMARY KEY,
  start_time INTEGER,
  duration INTEGER,
  radiant_win INTEGER,
  total_kills INTEGER,
  radiant_kills INTEGER,
  dire_kills INTEGER,
  avg_level REAL,
  hero_counts TEXT,
  first_blood_time INTEGER,
  tower_kills INTEGER,
  roshan_kills INTEGER,
  patch_version TEXT,
  raw_json TEXT
);
"""

# Helper functions (same logic as before)
def _safe_get(d: Dict[str, Any], keys: List[str], default=None):
    for k in keys:
        if k in d:
            return d[k]
    return default

def _first_int(d: Dict[str, Any], keys: List[str]) -> Optional[int]:
    v = _safe_get(d, keys, None)
    if v is None:
        return None
    try:
        return int(v)
    except Exception:
        try:
            return int(float(v))
        except Exception:
            return None

def parse_match_from_json(raw: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    out['duration'] = _first_int(raw, ['duration', 'game_duration', 'match_duration'])
    out['start_time'] = _first_int(raw, ['start_time', 'starttime', 'start'])
    rv = raw.get('radiant_win')
    if rv is None:
        winner = raw.get('winner') or raw.get('winning_team')
        if isinstance(winner, str):
            out['radiant_win'] = 1 if 'radiant' in winner.lower() else 0
        else:
            out['radiant_win'] = None
    else:
        out['radiant_win'] = 1 if bool(rv) else 0

    radiant_kills = 0
    dire_kills = 0
    levels: List[int] = []
    hero_counts = Counter()
    players = raw.get('players') or []
    for p in players:
        try:
            kills = int(_safe_get(p, ['kills', 'kills_count'], 0) or 0)
        except Exception:
            kills = 0
        is_radiant = None
        if 'isRadiant' in p:
            is_radiant = bool(p.get('isRadiant'))
        elif 'player_slot' in p:
            try:
                is_radiant = int(p.get('player_slot', 0)) < 128
            except Exception:
                is_radiant = None
        if is_radiant:
            radiant_kills += kills
        elif is_radiant is False:
            dire_kills += kills
        else:
            team = p.get('team') or p.get('side')
            if isinstance(team, str) and 'radiant' in team.lower():
                radiant_kills += kills
            else:
                dire_kills += kills

        lvl = _first_int(p, ['level', 'xp_level', 'player_level'])
        if lvl is not None:
            levels.append(lvl)

        hero_id = _first_int(p, ['hero_id', 'hero', 'heroId'])
        if hero_id is not None:
            hero_counts[int(hero_id)] += 1

    out['radiant_kills'] = radiant_kills
    out['dire_kills'] = dire_kills
    out['total_kills'] = radiant_kills + dire_kills
    out['avg_level'] = (sum(levels) / len(levels)) if levels else None
    out['hero_counts'] = json.dumps(dict(hero_counts), ensure_ascii=False)
    out['first_blood_time'] = _first_int(raw, ['first_blood_time', 'firstblood_time', 'first_blood'])
    tower_r = _safe_get(raw, ['tower_status_radiant', 'tower_status_radiant_count'], 0) or 0
    tower_d = _safe_get(raw, ['tower_status_dire', 'tower_status_dire_count'], 0) or 0
    try:
        out['tower_kills'] = int(tower_r) + int(tower_d)
    except Exception:
        out['tower_kills'] = None
    out['roshan_kills'] = _first_int(raw, ['roshan_kills', 'roshan_kill_count']) or 0
    out['patch_version'] = _safe_get(raw, ['patch', 'patch_version', 'game_patch'])
    return out

def parse_match_from_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """
    Fallback parser: row is a dict of columns from matches table.
    Use available structured columns directly and attempt to reconstruct missing fields.
    """
    out: Dict[str, Any] = {}
    out['duration'] = row.get('duration')
    out['start_time'] = row.get('start_time') or row.get('starttime')
    # radiant_win may be stored as int/bool or as text
    rv = row.get('radiant_win')
    if rv is None:
        # try winner-like fields
        winner = row.get('winner') or row.get('winning_team')
        if isinstance(winner, str):
            out['radiant_win'] = 1 if 'radiant' in winner.lower() else 0
        else:
            out['radiant_win'] = None
    else:
        try:
            out['radiant_win'] = 1 if int(rv) else 0
        except Exception:
            out['radiant_win'] = 1 if bool(rv) else 0

    # If players column exists and is JSON, parse it; otherwise leave kills None
    players_raw = row.get('players') or row.get('players_json') or row.get('players_raw')
    radiant_kills = None
    dire_kills = None
    avg_level = None
    hero_counts = {}
    if players_raw:
        try:
            players = players_raw if isinstance(players_raw, list) else json.loads(players_raw)
            radiant_kills = 0
            dire_kills = 0
            levels = []
            hc = Counter()
            for p in players:
                kills = int(_safe_get(p, ['kills', 'kills_count'], 0) or 0)
                is_radiant = None
                if 'isRadiant' in p:
                    is_radiant = bool(p.get('isRadiant'))
                elif 'player_slot' in p:
                    try:
                        is_radiant = int(p.get('player_slot', 0)) < 128
                    except Exception:
                        is_radiant = None
                if is_radiant:
                    radiant_kills += kills
                elif is_radiant is False:
                    dire_kills += kills
                else:
                    team = p.get('team') or p.get('side')
                    if isinstance(team, str) and 'radiant' in team.lower():
                        radiant_kills += kills
                    else:
                        dire_kills += kills
                lvl = _first_int(p, ['level', 'xp_level', 'player_level'])
                if lvl is not None:
                    levels.append(lvl)
                hero_id = _first_int(p, ['hero_id', 'hero', 'heroId'])
                if hero_id is not None:
                    hc[int(hero_id)] += 1
            hero_counts = dict(hc)
            avg_level = (sum(levels) / len(levels)) if levels else None
        except Exception:
            radiant_kills = row.get('radiant_kills')
            dire_kills = row.get('dire_kills')
    # If kills not parsed, try direct columns
    if radiant_kills is None:
        radiant_kills = row.get('radiant_kills') or 0
    if dire_kills is None:
        dire_kills = row.get('dire_kills') or 0

    out['radiant_kills'] = radiant_kills
    out['dire_kills'] = dire_kills
    out['total_kills'] = (radiant_kills or 0) + (dire_kills or 0)
    out['avg_level'] = avg_level or row.get('avg_level')
    out['hero_counts'] = json.dumps(hero_counts, ensure_ascii=False)
    out['first_blood_time'] = row.get('first_blood_time') or row.get('firstblood_time')
    tower_r = row.get('tower_status_radiant') or row.get('tower_status_radiant_count') or 0
    tower_d = row.get('tower_status_dire') or row.get('tower_status_dire_count') or 0
    try:
        out['tower_kills'] = int(tower_r) + int(tower_d)
    except Exception:
        out['tower_kills'] = None
    out['roshan_kills'] = row.get('roshan_kills') or row.get('roshan_kill_count') or 0
    out['patch_version'] = row.get('patch') or row.get('patch_version') or row.get('game_patch')
    return out

# DB helpers and upsert (same as before)
UPSERT_SQL = """
INSERT OR REPLACE INTO match_features
(match_id,start_time,duration,radiant_win,total_kills,radiant_kills,dire_kills,avg_level,hero_counts,first_blood_time,tower_kills,roshan_kills,patch_version,raw_json)
VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
"""

def ensure_table(conn: sqlite3.Connection):
    cur = conn.cursor()
    cur.execute(CREATE_TABLE_SQL)
    conn.commit()

def upsert_batch(conn: sqlite3.Connection, rows: List[Tuple]):
    cur = conn.cursor()
    cur.executemany(UPSERT_SQL, rows)
    conn.commit()

def detect_json_column(conn: sqlite3.Connection) -> Optional[str]:
    cur = conn.cursor()
    cur.execute("PRAGMA table_info(matches)")
    cols = [r[1] for r in cur.fetchall()]  # r[1] is name
    for cand in JSON_CANDIDATES:
        if cand in cols:
            return cand
    return None

def fetch_rows_for_processing(conn: sqlite3.Connection, json_col: Optional[str], limit: Optional[int]) -> List[Tuple]:
    cur = conn.cursor()
    if json_col:
        q = f"SELECT match_id, {json_col} FROM matches WHERE {json_col} IS NOT NULL"
    else:
        # select a set of structured columns that might exist; use PRAGMA to check available columns
        cur.execute("PRAGMA table_info(matches)")
        cols = [r[1] for r in cur.fetchall()]
        # choose a safe subset
        selected = ["match_id"]
        for c in ("start_time","starttime","duration","radiant_win","radiant_kills","dire_kills","players","players_json","players_raw","first_blood_time","tower_status_radiant","tower_status_dire","roshan_kills","patch","patch_version"):
            if c in cols:
                selected.append(c)
        q = "SELECT " + ", ".join(selected) + " FROM matches"
        # filter out rows with no useful data if possible
        if "start_time" in selected:
            q += " WHERE start_time IS NOT NULL"
    if limit:
        q += f" LIMIT {int(limit)}"
    cur.execute(q)
    return cur.fetchall(), q, selected if not json_col else None

def run_etl_patched(db_path: str, limit: Optional[int], batch_size: int, drop_indexes_flag: bool):
    conn = sqlite3.connect(db_path, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        ensure_table(conn)
        json_col = detect_json_column(conn)
        if json_col:
            logger.info("Detected JSON column in matches: %s", json_col)
        else:
            logger.info("No JSON column detected; falling back to structured columns")

        rows, query_used, structured_cols = fetch_rows_for_processing(conn, json_col, limit)
        logger.info("Query used: %s", query_used)
        total = len(rows)
        logger.info("Found %d rows to process", total)

        to_insert = []
        processed = 0
        start_time = time.time()
        for r in rows:
            processed += 1
            try:
                if json_col:
                    match_id = int(r[0])
                    raw_text = r[1]
                    if not raw_text:
                        continue
                    if isinstance(raw_text, (bytes, bytearray)):
                        raw_text = raw_text.decode("utf-8", errors="ignore")
                    raw = json.loads(raw_text) if isinstance(raw_text, str) else raw_text
                    feat = parse_match_from_json(raw)
                    raw_json_store = json.dumps(raw, ensure_ascii=False)
                else:
                    # r is sqlite3.Row with selected structured columns
                    rowdict = {k: r[k] for k in r.keys()}
                    match_id = int(rowdict.get('match_id'))
                    feat = parse_match_from_row(rowdict)
                    # try to preserve raw JSON if there is any players/json column
                    raw_json_store = None
                    for cand in JSON_CANDIDATES:
                        if cand in rowdict and rowdict.get(cand):
                            raw_json_store = json.dumps(rowdict.get(cand), ensure_ascii=False)
                            break

                row_tuple = (
                    match_id,
                    feat.get('start_time'),
                    feat.get('duration'),
                    feat.get('radiant_win'),
                    feat.get('total_kills'),
                    feat.get('radiant_kills'),
                    feat.get('dire_kills'),
                    feat.get('avg_level'),
                    feat.get('hero_counts'),
                    feat.get('first_blood_time'),
                    feat.get('tower_kills'),
                    feat.get('roshan_kills'),
                    feat.get('patch_version'),
                    raw_json_store
                )
                to_insert.append(row_tuple)
            except Exception as e:
                logger.debug("Failed to process row: %s", e)
                continue

            if len(to_insert) >= batch_size:
                upsert_batch(conn, to_insert)
                logger.info("Inserted batch: %d/%d", processed, total)
                to_insert = []

        if to_insert:
            upsert_batch(conn, to_insert)
            logger.info("Inserted final batch. Total processed: %d", processed)

        elapsed = time.time() - start_time
        logger.info("ETL finished: processed=%d elapsed=%.2fs rows/sec=%.2f", processed, elapsed, processed / max(1.0, elapsed))

    finally:
        conn.close()

def parse_args():
    p = argparse.ArgumentParser(description="Patched ETL: auto-detect JSON column or fallback to structured columns")
    p.add_argument("--db", type=str, default="dota_hist.db", help="Path to sqlite DB")
    p.add_argument("--limit", type=int, default=0, help="Limit number of matches to process (0 = all)")
    p.add_argument("--batch-size", type=int, default=200, help="Number of rows per DB insert batch")
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    db = args.db
    limit = args.limit if args.limit and args.limit > 0 else None
    run_etl_patched(db, limit, args.batch_size, drop_indexes_flag=False)