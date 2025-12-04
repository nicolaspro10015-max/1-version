import sqlite3, json, ast, pandas as pd
conn = sqlite3.connect("dota_hist.db")
df = pd.read_sql_query("SELECT match_id, radiant_win, raw_json FROM match_features", conn)
print(df['radiant_win'].value_counts(dropna=False))
# показать первые 5 raw_json и попытки парсинга
for i, row in df.head(10).iterrows():
    raw = row['raw_json']
    parsed = None
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else raw
    except Exception:
        try:
            parsed = ast.literal_eval(raw)
        except Exception:
            parsed = None
    print(row['match_id'], "db:", row['radiant_win'], "parsed_radiant:", (parsed.get('radiant_win') if isinstance(parsed, dict) else None))
conn.close()
