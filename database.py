"""
database.py — SQLite schema + helpers
======================================
Tables:
  users          — name, user_id (auto)
  sessions       — per-session metadata
  emotion_checks — webcam VA snapshots
  recommendations — full recommendation log with RL state/action/reward
"""

import sqlite3
import json
import pandas as pd

DB_NAME = "emotion_music_real.db"


def get_connection():
    return sqlite3.connect(DB_NAME, check_same_thread=False)


def init_db():
    conn = get_connection()
    cur  = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS users (
        user_id   INTEGER PRIMARY KEY AUTOINCREMENT,
        name      TEXT UNIQUE,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS sessions (
        session_id        INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id           INTEGER,
        target_emotion    TEXT,
        target_valence    REAL,
        target_arousal    REAL,
        initial_valence   REAL,
        initial_arousal   REAL,
        initial_expression TEXT,
        created_at        TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS emotion_checks (
        check_id   INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id INTEGER,
        check_type TEXT,
        valence    REAL,
        arousal    REAL,
        expression TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS recommendations (
        rec_id             INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id         INTEGER,
        user_id            INTEGER,
        track_name         TEXT,
        artist_name        TEXT,
        genre              TEXT,
        popularity         REAL,
        valence            REAL,
        energy             REAL,
        danceability       REAL,
        tempo              REAL,
        acousticness       REAL,
        status             TEXT,
        rating             INTEGER,
        reward             REAL,
        emotion_improvement REAL,
        old_distance       REAL,
        new_distance       REAL,
        state_json         TEXT,
        action_json        TEXT,
        next_state_json    TEXT,
        created_at         TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)

    # ── Add user_id column to recommendations if upgrading old DB ──
    try:
        cur.execute("ALTER TABLE recommendations ADD COLUMN user_id INTEGER")
    except Exception:
        pass

    conn.commit()
    conn.close()


# ── User ────────────────────────────────────────────────────────

def get_or_create_user(name: str) -> int:
    conn = get_connection()
    cur  = conn.cursor()
    cur.execute("INSERT OR IGNORE INTO users(name) VALUES (?)", (name,))
    conn.commit()
    cur.execute("SELECT user_id FROM users WHERE name=?", (name,))
    result = cur.fetchone()
    conn.close()
    if result is None:
        raise RuntimeError("User creation failed")
    return result[0]


def get_all_users() -> list[dict]:
    conn = get_connection()
    cur  = conn.cursor()
    cur.execute("SELECT user_id, name, created_at FROM users ORDER BY user_id")
    rows = cur.fetchall()
    conn.close()
    return [{"user_id": r[0], "name": r[1], "created_at": r[2]} for r in rows]


# ── Session ─────────────────────────────────────────────────────

def create_session(user_id, target_emotion, target_v, target_a,
                   initial_v, initial_a, expression) -> int:
    conn = get_connection()
    cur  = conn.cursor()
    cur.execute("""
    INSERT INTO sessions(
        user_id, target_emotion, target_valence, target_arousal,
        initial_valence, initial_arousal, initial_expression
    ) VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (user_id, target_emotion, target_v, target_a,
          initial_v, initial_a, expression))
    conn.commit()
    sid = cur.lastrowid
    conn.close()
    return sid


# ── Emotion checks ──────────────────────────────────────────────

def save_emotion_check(session_id, check_type, v, a, expression):
    conn = get_connection()
    cur  = conn.cursor()
    cur.execute("""
    INSERT INTO emotion_checks(session_id, check_type, valence, arousal, expression)
    VALUES (?, ?, ?, ?, ?)
    """, (session_id, check_type, v, a, expression))
    conn.commit()
    conn.close()


def load_emotion_checks(user_id: int | None = None) -> pd.DataFrame:
    conn = get_connection()
    if user_id is not None:
        df = pd.read_sql_query("""
            SELECT ec.* FROM emotion_checks ec
            JOIN sessions s ON ec.session_id = s.session_id
            WHERE s.user_id = ?
        """, conn, params=(user_id,))
    else:
        df = pd.read_sql_query("SELECT * FROM emotion_checks", conn)
    conn.close()
    return df


# ── Recommendations ─────────────────────────────────────────────

def save_recommendation(session_id, user_id, row, status, rating,
                        reward, improvement, old_dist, new_dist,
                        state, action, next_state):
    conn = get_connection()
    cur  = conn.cursor()
    cur.execute("""
    INSERT INTO recommendations(
        session_id, user_id, track_name, artist_name, genre, popularity,
        valence, energy, danceability, tempo, acousticness,
        status, rating, reward, emotion_improvement, old_distance, new_distance,
        state_json, action_json, next_state_json
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        session_id, user_id,
        str(row["track_name"]), str(row["artist_name"]), str(row["genre"]),
        float(row["popularity"]), float(row["valence"]), float(row["energy"]),
        float(row["danceability"]), float(row["tempo"]), float(row["acousticness"]),
        str(status), int(rating), float(reward), float(improvement),
        float(old_dist), float(new_dist),
        json.dumps([float(x) for x in state]),
        json.dumps([float(x) for x in action]),
        json.dumps([float(x) for x in next_state]),
    ))
    conn.commit()
    conn.close()


def load_recommendations(user_id: int | None = None) -> pd.DataFrame:
    conn = get_connection()
    if user_id is not None:
        df = pd.read_sql_query(
            "SELECT * FROM recommendations WHERE user_id = ? ORDER BY rec_id",
            conn, params=(user_id,)
        )
    else:
        df = pd.read_sql_query(
            "SELECT * FROM recommendations ORDER BY rec_id", conn
        )
    conn.close()
    return df