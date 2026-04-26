import sqlite3
import pandas as pd
import json

DB_NAME = "emotion_music_real.db"


def get_connection():
    return sqlite3.connect(DB_NAME, check_same_thread=False)


def init_db():
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS users (
        user_id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT UNIQUE
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS sessions (
        session_id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        target_emotion TEXT,
        target_valence REAL,
        target_arousal REAL,
        initial_valence REAL,
        initial_arousal REAL,
        initial_expression TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS emotion_checks (
        check_id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id INTEGER,
        check_type TEXT,
        valence REAL,
        arousal REAL,
        expression TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS recommendations (
        rec_id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id INTEGER,
        track_name TEXT,
        artist_name TEXT,
        genre TEXT,
        popularity REAL,
        valence REAL,
        energy REAL,
        danceability REAL,
        tempo REAL,
        acousticness REAL,
        status TEXT,
        rating INTEGER,
        reward REAL,
        emotion_improvement REAL,
        old_distance REAL,
        new_distance REAL,
        state_json TEXT,
        action_json TEXT,
        next_state_json TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)

    conn.commit()
    conn.close()


def get_or_create_user(name):
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("INSERT OR IGNORE INTO users(name) VALUES (?)", (name,))
    conn.commit()

    cur.execute("SELECT user_id FROM users WHERE name=?", (name,))
    result = cur.fetchone()

    if result is None:
        raise Exception("User creation failed")

    user_id = result[0]
    conn.close()
    return user_id


def create_session(user_id, target_emotion, target_v, target_a, initial_v, initial_a, expression):
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
    INSERT INTO sessions(
        user_id, target_emotion, target_valence, target_arousal,
        initial_valence, initial_arousal, initial_expression
    )
    VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (user_id, target_emotion, target_v, target_a, initial_v, initial_a, expression))

    conn.commit()
    sid = cur.lastrowid
    conn.close()
    return sid


def save_emotion_check(session_id, check_type, v, a, expression):
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
    INSERT INTO emotion_checks(session_id, check_type, valence, arousal, expression)
    VALUES (?, ?, ?, ?, ?)
    """, (session_id, check_type, v, a, expression))

    conn.commit()
    conn.close()


def save_recommendation(session_id, row, status, rating, reward, improvement, old_dist, new_dist, state, action, next_state):
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
    INSERT INTO recommendations(
        session_id, track_name, artist_name, genre, popularity,
        valence, energy, danceability, tempo, acousticness,
        status, rating, reward, emotion_improvement, old_distance, new_distance,
        state_json, action_json, next_state_json
    )
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        session_id,
        str(row["track_name"]),
        str(row["artist_name"]),
        str(row["genre"]),
        float(row["popularity"]),
        float(row["valence"]),
        float(row["energy"]),
        float(row["danceability"]),
        float(row["tempo"]),
        float(row["acousticness"]),
        str(status),
        int(rating),
        float(reward),
        float(improvement),
        float(old_dist),
        float(new_dist),
        json.dumps([float(x) for x in state]),
        json.dumps([float(x) for x in action]),
        json.dumps([float(x) for x in next_state]),
    ))

    conn.commit()
    conn.close()


def load_recommendations():
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM recommendations", conn)
    conn.close()
    return df


def load_emotion_checks():
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM emotion_checks", conn)
    conn.close()
    return df