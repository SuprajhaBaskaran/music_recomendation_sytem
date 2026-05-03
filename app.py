import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import torch
import json
import math
import requests

from utils import (
    TARGET_EMOTIONS,
    load_dataset,
    target_to_va,
    euclidean_distance,
    calculate_reward,
    precision_at_k,
    ndcg_at_k,
    diversity_score,
    DISTANCE_THRESHOLD,
)

from emotion_model import EmoNetValenceArousal
from recommender import MusicRecommender
from sac_agent import SACAgent
from database import (
    init_db,
    get_or_create_user,
    create_session,
    save_emotion_check,
    save_recommendation,
    load_recommendations,
    load_emotion_checks,
)

# ──────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────
# DISTANCE_THRESHOLD = imported from utils.py  (currently 0.50)

st.set_page_config(
    page_title="EmoTune · AI Music Recommender",
    layout="wide",
    page_icon="🎵",
)

# ──────────────────────────────────────────────────────────────
# GLOBAL CSS
# ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── App background ── */
.stApp {
    background: linear-gradient(135deg, #0d0d1a 0%, #1a1a2e 60%, #16213e 100%);
    min-height: 100vh;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f0f24 0%, #1a1a3e 100%);
    border-right: 1px solid rgba(108, 99, 255, 0.2);
}
[data-testid="stSidebar"] .stRadio > label { color: #a0a0c8 !important; }
[data-testid="stSidebar"] .stRadio [data-baseweb="radio"] { background: transparent; }

/* ── Song card ── */
.song-card {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(108, 99, 255, 0.25);
    border-radius: 16px;
    padding: 20px 24px;
    margin: 10px 0;
    backdrop-filter: blur(10px);
    transition: border-color 0.25s ease, transform 0.2s ease;
}
.song-card:hover {
    border-color: rgba(108, 99, 255, 0.6);
    transform: translateY(-2px);
}
.song-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #e8e8ff;
    margin: 0 0 3px 0;
}
.song-artist {
    font-size: 0.85rem;
    color: #8888aa;
    margin: 0 0 12px 0;
}

/* ── Badges ── */
.badge-sac {
    background: linear-gradient(90deg, #6c63ff, #9b59b6);
    color: white;
    padding: 2px 9px;
    border-radius: 20px;
    font-size: 0.70rem;
    font-weight: 700;
    letter-spacing: 0.08em;
}
.badge-cold {
    background: linear-gradient(90deg, #2d9cdb, #1abc9c);
    color: white;
    padding: 2px 9px;
    border-radius: 20px;
    font-size: 0.70rem;
    font-weight: 700;
    letter-spacing: 0.08em;
}
.q-value {
    color: #8888aa;
    font-size: 0.75rem;
    font-family: 'Courier New', monospace;
    margin-left: 7px;
}
.feature-pill {
    display: inline-block;
    background: rgba(108, 99, 255, 0.12);
    border: 1px solid rgba(108, 99, 255, 0.28);
    color: #b0b0d8;
    padding: 2px 9px;
    border-radius: 12px;
    font-size: 0.72rem;
    margin: 2px 2px 2px 0;
}
.genre-pill {
    display: inline-block;
    background: rgba(255, 255, 255, 0.07);
    color: #8888aa;
    padding: 2px 10px;
    border-radius: 12px;
    font-size: 0.72rem;
    margin-bottom: 10px;
}

/* ── SAC panel ── */
.sac-panel {
    background: rgba(108, 99, 255, 0.06);
    border: 1px solid rgba(108, 99, 255, 0.28);
    border-radius: 14px;
    padding: 16px 18px;
    margin-top: 14px;
}
.sac-panel-title {
    font-size: 0.72rem;
    letter-spacing: 0.13em;
    font-weight: 700;
    color: #6c63ff;
    text-transform: uppercase;
}
.sac-status-completed {
    background: #27ae60;
    color: white;
    padding: 2px 10px;
    border-radius: 20px;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.08em;
}
.sac-status-warmup {
    background: #e67e22;
    color: white;
    padding: 2px 10px;
    border-radius: 20px;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.08em;
}
.sac-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 8px;
    font-size: 0.78rem;
    color: #8888aa;
    margin: 12px 0;
}
.sac-val { color: #e8e8ff; font-weight: 600; }
.live-stats {
    font-family: 'Courier New', monospace;
    font-size: 0.75rem;
    color: #7fff7f;
    background: rgba(0, 0, 0, 0.35);
    padding: 8px 12px;
    border-radius: 8px;
    margin-top: 8px;
    line-height: 1.5;
}
.warmup-msg {
    color: #e67e22;
    font-size: 0.78rem;
    margin-top: 8px;
}

/* ── Metric card ── */
.metric-card {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 14px;
    padding: 14px 16px;
    text-align: center;
    margin-bottom: 8px;
}
.metric-value {
    font-size: 1.35rem;
    font-weight: 800;
    color: #6c63ff;
}
.metric-label {
    font-size: 0.70rem;
    color: #8888aa;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 2px;
}

/* ── Success banner ── */
.success-banner {
    background: linear-gradient(135deg, rgba(39,174,96,0.18), rgba(26,188,156,0.18));
    border: 1px solid rgba(39, 174, 96, 0.5);
    border-radius: 20px;
    padding: 30px 24px;
    text-align: center;
    margin: 20px 0;
}

/* ── Progress label ── */
.progress-label {
    font-size: 0.80rem;
    color: #8888aa;
    margin-bottom: 4px;
}

/* ── Session info box ── */
.session-box {
    background: rgba(108, 99, 255, 0.08);
    border: 1px solid rgba(108, 99, 255, 0.28);
    border-radius: 12px;
    padding: 14px 16px;
    font-size: 0.82rem;
}
.session-box-title {
    font-size: 0.68rem;
    letter-spacing: 0.12em;
    font-weight: 700;
    color: #6c63ff;
    text-transform: uppercase;
    margin-bottom: 8px;
}

/* ── Section divider ── */
.section-div {
    border: none;
    border-top: 1px solid rgba(108, 99, 255, 0.15);
    margin: 18px 0;
}

/* ── Page title ── */
.page-title {
    font-size: 2rem;
    font-weight: 800;
    color: #e8e8ff;
    margin-bottom: 6px;
}
.page-subtitle {
    font-size: 0.88rem;
    color: #8888aa;
    margin-bottom: 20px;
}
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────
# DATABASE + CACHED RESOURCES
# ──────────────────────────────────────────────────────────────
init_db()


@st.cache_data
def get_data():
    return load_dataset("spotify_data.csv")


@st.cache_resource
def get_emotion_model():
    return EmoNetValenceArousal(
        n_expression=8,
        image_size=256,
        checkpoint_path="emonet/pretrained/emonet_8.pth",
    )


@st.cache_resource
def get_agent():
    return SACAgent(batch_size=16)


df = get_data()

# ──────────────────────────────────────────────────────────────
# SESSION STATE INIT
# ──────────────────────────────────────────────────────────────
if "recommender" not in st.session_state:
    st.session_state.recommender = MusicRecommender(df)
if "agent" not in st.session_state:
    st.session_state.agent = get_agent()
if "played_songs" not in st.session_state:
    st.session_state.played_songs = set()
if "recent_features" not in st.session_state:
    st.session_state.recent_features = []
if "recent_ratings" not in st.session_state:
    st.session_state.recent_ratings = []
if "recommendations" not in st.session_state:
    st.session_state.recommendations = None
if "last_action" not in st.session_state:
    st.session_state.last_action = None
if "last_state" not in st.session_state:
    st.session_state.last_state = None
if "emotion_history" not in st.session_state:
    st.session_state.emotion_history = []
if "round_num" not in st.session_state:
    st.session_state.round_num = 0
if "initial_dist" not in st.session_state:
    st.session_state.initial_dist = None
if "sac_method" not in st.session_state:
    st.session_state.sac_method = "cold"
if "last_q_values" not in st.session_state:
    st.session_state.last_q_values = []
if "last_update_info" not in st.session_state:
    st.session_state.last_update_info = None


# ──────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ──────────────────────────────────────────────────────────────
def build_state(current_v, current_a, target_v, target_a):
    mood_dist = euclidean_distance(current_v, current_a, target_v, target_a)

    if st.session_state.recent_features:
        arr = np.array(st.session_state.recent_features[-3:])
        avg_song_valence = float(np.mean(arr[:, 0]))
        avg_song_energy = float(np.mean(arr[:, 1]))
        avg_song_danceability = float(np.mean(arr[:, 2]))
    else:
        avg_song_valence = avg_song_energy = avg_song_danceability = 0.0

    if st.session_state.recent_ratings:
        avg_feedback_scaled = float(
            np.mean([(r - 3.0) / 2.0 for r in st.session_state.recent_ratings[-3:]])
        )
    else:
        avg_feedback_scaled = 0.0

    count_norm = min(len(st.session_state.played_songs) / 20.0, 1.0)

    return [
        float(current_v), float(current_a),
        float(target_v), float(target_a),
        float(min(mood_dist / 2.0, 1.0)),
        float(avg_song_valence), float(avg_song_energy), float(avg_song_danceability),
        float(avg_feedback_scaled), float(count_norm),
    ]


@st.cache_data(show_spinner=False)
def get_preview_url(track_name: str, artist_name: str) -> str | None:
    """
    Get a 30-second preview MP3 URL.
    Primary:  Apple iTunes Search API  (no key, huge catalog)
    Fallback: Deezer Search API        (no key)
    Returns URL string or None.
    """
    # ── 1. iTunes (most reliable) ──────────────────────────────
    try:
        query = f"{track_name} {artist_name}"
        url   = (
            "https://itunes.apple.com/search"
            f"?term={requests.utils.quote(query)}"
            "&media=music&entity=song&limit=5"
        )
        resp = requests.get(url, timeout=6)
        if resp.status_code == 200:
            results = resp.json().get("results", [])
            for r in results:
                preview = r.get("previewUrl", "")
                if preview:
                    return preview          # direct .m4a / .mp3 URL
    except Exception:
        pass

    # ── 2. Deezer fallback ─────────────────────────────────────
    try:
        query = f"{track_name} {artist_name}"
        url   = (
            "https://api.deezer.com/search"
            f"?q={requests.utils.quote(query)}&limit=5"
        )
        resp = requests.get(url, timeout=6)
        if resp.status_code == 200:
            for item in resp.json().get("data", []):
                preview = item.get("preview", "")
                if preview:
                    return preview
    except Exception:
        pass

    return None


def compute_q_value(state, song_row):
    """Compute min(Q1, Q2) for a song relative to the current state."""
    try:
        agent = st.session_state.agent
        feature_cols = ["valence", "energy", "danceability", "tempo_scaled", "acousticness"]
        action = np.array([float(song_row[c]) for c in feature_cols], dtype=np.float32)
        state_t = torch.tensor(np.array(state, dtype=np.float32)).unsqueeze(0).to(agent.device)
        action_t = torch.tensor(action).unsqueeze(0).to(agent.device)
        with torch.no_grad():
            q1 = agent.q1(state_t, action_t).item()
            q2 = agent.q2(state_t, action_t).item()
        return float(min(q1, q2))
    except Exception:
        return 0.0


def plot_va_grid(history, target_v, target_a):
    """
    3×3 Valence-Arousal grid.
    White filled circle  = current emotion
    Circle + inner dot   = target emotion
    Line                 = trajectory over rounds
    """
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    fig.patch.set_facecolor("#0d0d1a")
    ax.set_facecolor("#0d0d1a")

    # Draw 3×3 cell borders (dashed)
    for v in [-1/3, 1/3]:
        ax.axvline(x=v, color="#2a2a44", linewidth=0.9, linestyle="--")
    for a in [-1/3, 1/3]:
        ax.axhline(y=a, color="#2a2a44", linewidth=0.9, linestyle="--")

    # Centre axes
    ax.axvline(x=0, color="#33334a", linewidth=0.4)
    ax.axhline(y=0, color="#33334a", linewidth=0.4)

    # Zone labels  (valence-x, arousal-y, label)
    zones = [
        (-0.67,  0.67, "TENSE"),
        ( 0.00,  0.67, "ALERT"),
        ( 0.67,  0.67, "EXCITED"),
        (-0.67,  0.00, "SAD"),
        ( 0.00,  0.00, "NEUTRAL"),
        ( 0.67,  0.00, "HAPPY"),
        (-0.67, -0.67, "DEPRESSED"),
        ( 0.00, -0.67, "CALM"),
        ( 0.67, -0.67, "CONTENT"),
    ]
    for vx, ay, label in zones:
        ax.text(
            vx, ay, label,
            ha="center", va="center",
            fontsize=6.2, color="#444466",
            fontweight="500", fontfamily="DejaVu Sans",
        )

    # Axis edge labels
    ax.text(-1.05, 0, "− VALENCE", ha="right",  va="center", fontsize=5.5, color="#555577")
    ax.text( 1.05, 0, "VALENCE +", ha="left",   va="center", fontsize=5.5, color="#555577")
    ax.text( 0,  1.09, "AROUSAL +", ha="center", va="bottom", fontsize=5.5, color="#555577")
    ax.text( 0, -1.09, "AROUSAL −", ha="center", va="top",    fontsize=5.5, color="#555577")

    # Trajectory path
    if len(history) > 1:
        pts = np.array(history)
        ax.plot(pts[:, 0], pts[:, 1],
                color="#7777cc", linewidth=1.3, alpha=0.65, zorder=3)

    # Target marker: hollow circle + inner dot  (like reference image)
    ax.plot(target_v, target_a, "o",
            markersize=14,
            markerfacecolor="none",
            markeredgecolor="#ccccee",
            markeredgewidth=1.5,
            zorder=5)
    ax.plot(target_v, target_a, "o",
            markersize=5,
            markerfacecolor="#ccccee",
            markeredgecolor="none",
            zorder=6)

    # Current position: filled white circle
    if history:
        cv, ca = history[-1]
        ax.plot(cv, ca, "o",
                markersize=15,
                markerfacecolor="#ffffff",
                markeredgecolor="#aaaacc",
                markeredgewidth=1.2,
                zorder=7)

    ax.set_xlim(-1.12, 1.12)
    ax.set_ylim(-1.12, 1.12)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#222240")

    plt.tight_layout(pad=0.3)
    return fig


def _styled_dark_chart(figsize=(5, 3)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("#0d0d1a")
    ax.set_facecolor("#111128")
    ax.tick_params(colors="#8888aa")
    for spine in ax.spines.values():
        spine.set_color("#2a2a44")
    return fig, ax


def render_sac_panel(update_info, sac_params):
    """SAC Training · Live Hyperparameters panel (styled like reference image)."""
    buf = len(st.session_state.agent.replay)
    updated = update_info and update_info.get("updated")

    if updated:
        status_cls = "sac-status-completed"
        status_txt = "COMPLETED"
    else:
        status_cls = "sac-status-warmup"
        status_txt = "WARMING UP"

    # Live stats string
    if updated:
        q1l = update_info.get("q1_loss", 0.0)
        q2l = update_info.get("q2_loss", 0.0)
        al  = update_info.get("actor_loss", 0.0)
        buf_size = update_info.get("buffer_size", buf)
        live_html = f"""
        <div class="live-stats">
            actor {al:.3f} &nbsp;·&nbsp; critic {((q1l + q2l) / 2):.3f}
            &nbsp;·&nbsp; α {sac_params['alpha']:.3f}
            &nbsp;·&nbsp; Q buffer {buf_size}
        </div>"""
    elif update_info and not updated:
        need = max(0, st.session_state.agent.batch_size - buf)
        live_html = f"""
        <div class="warmup-msg">
            ⚡ Collecting experience &mdash; {need} more interactions needed
        </div>"""
    else:
        live_html = ""

    st.markdown(f"""
    <div class="sac-panel">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
            <span class="sac-panel-title">SAC TRAINING &nbsp;·&nbsp; LIVE HYPERPARAMETERS</span>
            <span class="{status_cls}">{status_txt}</span>
        </div>
        <div class="sac-grid">
            <div>batch_size <span class="sac-val">{sac_params['batch_size']}</span></div>
            <div>actor_lr <span class="sac-val">{sac_params['actor_lr']:.4f}</span></div>
            <div>critic_lr <span class="sac-val">{sac_params['critic_lr']:.4f}</span></div>
            <div>alpha <span class="sac-val">{sac_params['alpha']:.3f}</span></div>
            <div>gamma <span class="sac-val">{sac_params['gamma']:.3f}</span></div>
            <div>tau <span class="sac-val">{sac_params['tau']:.4f}</span></div>
        </div>
        <div style="font-size:0.76rem;color:#8888aa;">
            Replay buffer: <span style="color:#6c63ff;font-weight:700;">{buf}</span> transitions
        </div>
        {live_html}
    </div>
    """, unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:20px 0 10px;">
        <div style="font-size:2.2rem;">🎵</div>
        <div style="font-size:1.15rem;font-weight:800;color:#e8e8ff;letter-spacing:0.03em;">EmoTune</div>
        <div style="font-size:0.68rem;color:#6c63ff;letter-spacing:0.14em;margin-top:2px;">
            AI MUSIC RECOMMENDER
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr class='section-div'>", unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        [
            "🔐  Login",
            "🎭  Capture Emotion",
            "🎵  Recommendations",
            "📊  Dashboard",
            "🧪  RL Evaluation",
        ],
        label_visibility="collapsed",
    )

    st.markdown("<hr class='section-div'>", unsafe_allow_html=True)

    # Session info panel
    if "user_name" in st.session_state:
        target_line = (
            f'<div style="color:#a0a0c8;font-size:0.8rem;margin-top:5px;">'
            f'🎯 Target: <b style="color:#e8e8ff;">'
            f'{st.session_state.get("target_emotion", "—").capitalize()}</b></div>'
            if "target_emotion" in st.session_state else ""
        )
        songs_line = (
            f'<div style="color:#a0a0c8;font-size:0.8rem;margin-top:3px;">'
            f'🎵 Songs played: <b style="color:#e8e8ff;">{len(st.session_state.played_songs)}</b></div>'
            if st.session_state.played_songs else ""
        )
        round_line = (
            f'<div style="color:#a0a0c8;font-size:0.8rem;margin-top:3px;">'
            f'🔄 Round: <b style="color:#e8e8ff;">{st.session_state.round_num}</b></div>'
            if st.session_state.round_num > 0 else ""
        )
        dist_line = ""
        if "current_v" in st.session_state and "target_v" in st.session_state:
            d = euclidean_distance(
                st.session_state.current_v, st.session_state.current_a,
                st.session_state.target_v, st.session_state.target_a,
            )
            dist_line = (
                f'<div style="color:#a0a0c8;font-size:0.8rem;margin-top:3px;">'
                f'📏 Distance: <b style="color:#6c63ff;">{d:.3f}</b></div>'
            )

        st.markdown(f"""
        <div class="session-box">
            <div class="session-box-title">SESSION INFO</div>
            <div style="color:#e8e8ff;font-weight:700;">👤 {st.session_state.user_name}</div>
            {target_line}{songs_line}{round_line}{dist_line}
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="color:#555577;font-size:0.8rem;text-align:center;padding:8px;">
            Please login to begin
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<hr class='section-div'>", unsafe_allow_html=True)
    st.markdown(f"""
    <div style="font-size:0.68rem;color:#444466;text-align:center;line-height:1.8;">
        EmoNet + Soft Actor-Critic<br>
        Valence-Arousal Emotion Space<br>
        Spotify Audio Features · {len(df):,} tracks
    </div>
    """, unsafe_allow_html=True)

page_key = page.split("  ", 1)[-1].strip() if "  " in page else page


# ──────────────────────────────────────────────────────────────
# 1. LOGIN
# ──────────────────────────────────────────────────────────────
if page_key == "Login":
    st.markdown("""
    <div style="text-align:center;padding:50px 0 24px;">
        <div style="font-size:3rem;margin-bottom:8px;">🎵</div>
        <div class="page-title">Welcome to EmoTune</div>
        <div class="page-subtitle">AI-powered music that adapts to your emotions in real time</div>
    </div>
    """, unsafe_allow_html=True)

    _, col, _ = st.columns([1, 1.6, 1])
    with col:
        st.markdown("""
        <div style="background:rgba(255,255,255,0.04);border:1px solid rgba(108,99,255,0.28);
                    border-radius:20px;padding:30px 28px;">
        """, unsafe_allow_html=True)

        name = st.text_input("Your Name", placeholder="Enter your name…")

        if st.button("🚀  Login / Create Account", use_container_width=True):
            if name.strip():
                uid = get_or_create_user(name.strip())
                st.session_state.user_id = uid
                st.session_state.user_name = name.strip()
                st.success(f"✅  Welcome, {name}! Head to **Capture Emotion** to begin.")
            else:
                st.error("Please enter your name.")

        st.markdown("</div>", unsafe_allow_html=True)

    # Feature highlights
    st.markdown("<br><br>", unsafe_allow_html=True)
    f1, f2, f3 = st.columns(3)
    for col, icon, title, desc in [
        (f1, "🧠", "EmoNet Detection", "Real-time valence-arousal from your webcam"),
        (f2, "🤖", "SAC Reinforcement Learning", "Agent learns your preferences each round"),
        (f3, "🎯", "Emotion Targeting", "Music steers you towards your desired mood"),
    ]:
        with col:
            st.markdown(f"""
            <div class="metric-card" style="padding:20px;">
                <div style="font-size:1.8rem;margin-bottom:8px;">{icon}</div>
                <div style="font-weight:700;color:#e8e8ff;margin-bottom:6px;">{title}</div>
                <div style="font-size:0.82rem;color:#8888aa;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# 2. CAPTURE EMOTION + START SESSION
# ──────────────────────────────────────────────────────────────
elif page_key == "Capture Emotion":
    st.markdown('<div class="page-title">🎭 Capture Your Emotion</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Point your webcam at your face and let EmoNet read your current mood</div>', unsafe_allow_html=True)

    if "user_id" not in st.session_state:
        st.warning("Please login first.")
        st.stop()

    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        target_emotion = st.selectbox(
            "🎯 Target Emotional State",
            list(TARGET_EMOTIONS.keys()),
            format_func=str.capitalize,
        )
        target_v, target_a = target_to_va(target_emotion)

        st.markdown(f"""
        <div style="margin:10px 0 16px;padding:12px 16px;
                    background:rgba(108,99,255,0.1);
                    border-left:3px solid #6c63ff;border-radius:8px;
                    font-size:0.85rem;">
            <span style="color:#8888aa;">Target VA: </span>
            <span style="color:#e8e8ff;font-weight:700;">({target_v:.2f}, {target_a:.2f})</span>
        </div>
        """, unsafe_allow_html=True)

        if st.button("📸  Capture Current Emotion", use_container_width=True):
            try:
                with st.spinner("Analysing your emotion via EmoNet…"):
                    model = get_emotion_model()
                    frame, pred = model.capture_and_predict()

                st.image(frame, caption="Captured frame", channels="RGB")
                st.session_state.current_v = pred["valence"]
                st.session_state.current_a = pred["arousal"]
                st.session_state.current_expression = pred["expression"]

                st.success(
                    f"Detected **{pred['expression']}** · "
                    f"V: {pred['valence']:.3f} · A: {pred['arousal']:.3f}"
                )
            except Exception as e:
                st.error(str(e))
                st.stop()

        if "current_v" in st.session_state:
            st.markdown(f"""
            <div style="padding:14px 16px;margin:12px 0;
                        background:rgba(255,255,255,0.04);
                        border:1px solid rgba(255,255,255,0.1);border-radius:12px;">
                <div style="color:#8888aa;font-size:0.75rem;text-transform:uppercase;
                            letter-spacing:0.08em;margin-bottom:4px;">Current emotion</div>
                <div style="color:#e8e8ff;font-weight:700;font-size:1.05rem;">
                    {st.session_state.current_expression}
                </div>
                <div style="color:#8888aa;font-size:0.82rem;margin-top:2px;">
                    V: {st.session_state.current_v:.3f} &nbsp;·&nbsp;
                    A: {st.session_state.current_a:.3f}
                </div>
            </div>
            """, unsafe_allow_html=True)

            if st.button("▶  Start New Session", use_container_width=True):
                sid = create_session(
                    st.session_state.user_id,
                    target_emotion, target_v, target_a,
                    st.session_state.current_v,
                    st.session_state.current_a,
                    st.session_state.current_expression,
                )
                save_emotion_check(
                    sid, "initial",
                    st.session_state.current_v,
                    st.session_state.current_a,
                    st.session_state.current_expression,
                )

                initial_dist = euclidean_distance(
                    st.session_state.current_v, st.session_state.current_a,
                    target_v, target_a,
                )

                st.session_state.session_id = sid
                st.session_state.target_emotion = target_emotion
                st.session_state.target_v = target_v
                st.session_state.target_a = target_a
                st.session_state.initial_dist = max(initial_dist, 1e-6)
                st.session_state.played_songs = set()
                st.session_state.recent_features = []
                st.session_state.recent_ratings = []
                st.session_state.recommendations = None
                st.session_state.last_state = None
                st.session_state.last_action = None
                st.session_state.emotion_history = [
                    (st.session_state.current_v, st.session_state.current_a)
                ]
                st.session_state.round_num = 0
                st.session_state.last_update_info = None
                st.session_state.last_q_values = []

                st.success(f"✅  Session started! (ID: {sid}) — go to **Recommendations**.")

    with col_right:
        # Always show the VA grid; show current position if captured
        hist = st.session_state.get("emotion_history", [])
        if not hist and "current_v" in st.session_state:
            hist = [(st.session_state.current_v, st.session_state.current_a)]
        tv, ta = target_to_va(target_emotion)
        fig = plot_va_grid(hist, tv, ta)
        st.pyplot(fig, use_container_width=True)
        st.markdown("""
        <div style="text-align:center;font-size:0.75rem;color:#555577;margin-top:-6px;">
            ● current &nbsp;&nbsp; ⊙ target &nbsp;&nbsp; — trajectory
        </div>
        """, unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# 3. RECOMMENDATIONS  (auto-loop)
# ──────────────────────────────────────────────────────────────
elif page_key == "Recommendations":
    if "session_id" not in st.session_state:
        st.warning("Please start a session first (Capture Emotion page).")
        st.stop()
    if "current_v" not in st.session_state:
        st.warning("Please capture your emotion first.")
        st.stop()

    current_v = st.session_state.current_v
    current_a = st.session_state.current_a
    target_v  = st.session_state.target_v
    target_a  = st.session_state.target_a

    mood_dist    = euclidean_distance(current_v, current_a, target_v, target_a)
    initial_dist = st.session_state.get("initial_dist") or max(mood_dist, 1e-6)
    # ── Blended progress: 70% rating signal + 30% distance signal ──
    # Pure distance-to-target crashes to 0% when webcam captures neutral face
    # (user is clicking buttons, not expressing emotion from music)
    distance_progress = float(np.clip(1.0 - (mood_dist / initial_dist), 0.0, 1.0))
    if st.session_state.recent_ratings:
        rating_avg = float(np.mean(st.session_state.recent_ratings[-5:]))
        rating_progress = float(np.clip((rating_avg - 1.0) / 4.0, 0.0, 1.0))
    else:
        rating_progress = 0.0
    progress = float(np.clip(0.30 * distance_progress + 0.70 * rating_progress, 0.0, 1.0))

    # ── Stopping condition (minimum 3 rounds before success) ──
    if mood_dist < DISTANCE_THRESHOLD and st.session_state.round_num >= 3:
        st.markdown(f"""
        <div class="success-banner">
            <div style="font-size:2.8rem;margin-bottom:10px;">🎉</div>
            <div style="font-size:1.6rem;font-weight:800;color:#27ae60;">
                Target Emotion Reached!
            </div>
            <div style="color:#a0a0c8;margin-top:10px;font-size:0.95rem;">
                Your mood has transitioned to
                <b style="color:#e8e8ff;">
                    {st.session_state.target_emotion.capitalize()}
                </b>
                in <b style="color:#e8e8ff;">{st.session_state.round_num}</b> round(s).
            </div>
            <div style="color:#8888aa;font-size:0.80rem;margin-top:6px;">
                Distance to target: {mood_dist:.3f} &nbsp;(threshold: {DISTANCE_THRESHOLD})
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.balloons()
        st.stop()

    # ── Header ───────────────────────────────────────────────
    hc1, hc2 = st.columns([3, 1])
    with hc1:
        st.markdown(
            f'<div class="page-title">🎵 Round {st.session_state.round_num + 1}</div>',
            unsafe_allow_html=True,
        )
    with hc2:
        st.markdown(f"""
        <div style="text-align:right;padding-top:18px;">
            <span style="color:#8888aa;font-size:0.85rem;">Target: </span>
            <span style="color:#6c63ff;font-weight:700;font-size:0.95rem;">
                {st.session_state.target_emotion.capitalize()}
            </span>
        </div>
        """, unsafe_allow_html=True)

    # ── Progress bar ─────────────────────────────────────────
    st.markdown(
        f'<div class="progress-label">'
        f'Progress toward {st.session_state.target_emotion.capitalize()}: '
        f'<b style="color:#6c63ff;">{progress:.0%}</b>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.progress(progress)

    # ── Metric strip ─────────────────────────────────────────
    mc1, mc2, mc3, mc4 = st.columns(4)
    for col_m, val, label in [
        (mc1, f"{current_v:.2f}", "Current Valence"),
        (mc2, f"{current_a:.2f}", "Current Arousal"),
        (mc3, f"{mood_dist:.3f}", "Distance to Target"),
        (mc4, str(len(st.session_state.played_songs)), "Songs Played"),
    ]:
        with col_m:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{val}</div>
                <div class="metric-label">{label}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Two-column layout: VA Grid + SAC | Song cards ────────
    col_grid, col_songs = st.columns([5, 8], gap="large")

    state = build_state(current_v, current_a, target_v, target_a)

    # Generate recommendations automatically if slot is empty
    if st.session_state.recommendations is None:
        use_cold = len(st.session_state.played_songs) < 3

        if use_cold:
            recs = st.session_state.recommender.cold_start_recommend(
                target_v, target_a,
                played_songs=st.session_state.played_songs,
                n=3,
            )
            action = recs[
                ["valence", "energy", "danceability", "tempo_scaled", "acousticness"]
            ].mean().values
            st.session_state.sac_method = "cold"
        else:
            action = st.session_state.agent.select_action(state, deterministic=False)
            recs = st.session_state.recommender.recommend_from_action(
                action,
                played_songs=st.session_state.played_songs,
                n=3,
            )
            st.session_state.sac_method = "sac"

        q_vals = [compute_q_value(state, recs.iloc[i]) for i in range(len(recs))]

        st.session_state.recommendations = recs
        st.session_state.last_state      = state
        st.session_state.last_action     = action
        st.session_state.last_q_values   = q_vals

    with col_grid:
        fig = plot_va_grid(st.session_state.emotion_history, target_v, target_a)
        st.pyplot(fig, use_container_width=True)
        st.markdown("""
        <div style="text-align:center;font-size:0.72rem;color:#555577;margin-top:-4px;margin-bottom:4px;">
            ● current &nbsp; ⊙ target &nbsp; — trajectory
        </div>
        """, unsafe_allow_html=True)

        render_sac_panel(
            st.session_state.last_update_info,
            {
                "batch_size": st.session_state.agent.batch_size,
                "actor_lr":   3e-4,
                "critic_lr":  3e-4,
                "alpha":      st.session_state.agent.alpha,
                "gamma":      st.session_state.agent.gamma,
                "tau":        st.session_state.agent.tau,
            },
        )

    with col_songs:
        method_label = st.session_state.sac_method.upper()
        st.markdown(
            f'<div style="color:#8888aa;font-size:0.8rem;margin-bottom:4px;">'
            f'Recommended for you &nbsp;·&nbsp; '
            f'<span style="color:{("#6c63ff" if method_label == "SAC" else "#2d9cdb")};">'
            f'{method_label} selection</span></div>',
            unsafe_allow_html=True,
        )

        user_inputs = []

        for i, (idx, row) in enumerate(
            st.session_state.recommendations.iterrows(), start=1
        ):
            q_val      = st.session_state.last_q_values[i - 1] if st.session_state.last_q_values else 0.0
            badge_cls  = "badge-sac" if method_label == "SAC" else "badge-cold"

            st.markdown(f"""
            <div class="song-card">
                <div style="display:flex;justify-content:space-between;align-items:flex-start;">
                    <div>
                        <div class="song-title">{i}. {row['track_name']}</div>
                        <div class="song-artist">{row['artist_name']}</div>
                    </div>
                    <div style="white-space:nowrap;padding-top:2px;">
                        <span class="{badge_cls}">{method_label}</span>
                        <span class="q-value">Q {q_val:.2f}</span>
                    </div>
                </div>
                <div><span class="genre-pill">🎵 {row['genre']}</span></div>
                <div>
                    <span class="feature-pill">♫ val {row['valence']:.2f}</span>
                    <span class="feature-pill">⚡ nrg {row['energy']:.2f}</span>
                    <span class="feature-pill">💃 dnc {row['danceability']:.2f}</span>
                    <span class="feature-pill">🎹 acs {row['acousticness']:.2f}</span>
                    <span class="feature-pill">🥁 {row['tempo']:.0f} bpm</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # ── Custom audio player with JS progress bar ───────
            preview_url = get_preview_url(row['track_name'], row['artist_name'])
            status_key  = f"status_val_{idx}_{st.session_state.round_num}"
            if status_key not in st.session_state:
                st.session_state[status_key] = "Played fully"  # default = played unless skipped

            if preview_url:
                import streamlit.components.v1 as components
                audio_html = f"""
                <audio id="aud{i}" src="{preview_url}" controls
                  style="width:100%;margin:6px 0 2px;"
                  ontimeupdate="tp({i},this)"
                  onended="document.getElementById('pb{i}').style.background='#27ae60';">
                </audio>
                <div style="height:4px;background:rgba(108,99,255,0.2);
                            border-radius:3px;margin-bottom:10px;">
                  <div id="pb{i}" style="height:4px;background:#6c63ff;
                       border-radius:3px;width:0%;transition:width 0.4s;"></div>
                </div>
                <script>
                  function tp(n,a){{
                    if(!a.duration)return;
                    var p=(a.currentTime/a.duration)*100;
                    document.getElementById('pb'+n).style.width=p+'%';
                  }}
                </script>
                """
                components.html(audio_html, height=85)
            else:
                st.markdown(
                    "<div style='color:#555577;font-size:0.75rem;padding:4px 0;'>"
                    "🔇 Preview not available</div>",
                    unsafe_allow_html=True,
                )

            # ── Only SKIP button — rest is automatic ───────────
            current_status = st.session_state[status_key]
            if current_status == "Skipped early":
                st.markdown(
                    "<div style='color:#e74c3c;font-size:0.78rem;margin-bottom:6px;'>"
                    "⏭ <b>Skipped</b> — penalised in reward</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    "<div style='color:#27ae60;font-size:0.78rem;margin-bottom:6px;'>"
                    "🎵 <b>Played</b> — click Skip below only if you skipped it</div>",
                    unsafe_allow_html=True,
                )

            if st.button(
                "⏭  Skip this song",
                key=f"btn_skip_{idx}_{st.session_state.round_num}",
            ):
                st.session_state[status_key] = "Skipped early"
                st.rerun()

            # ── Auto-rating based on status ─────────────────────
            status = st.session_state[status_key]
            if status == "Skipped early":
                rating = 1          # auto-penalise, no slider
                st.markdown(
                    "<div style='color:#e74c3c;font-size:0.78rem;margin:2px 0 10px;'>"
                    "⭐ Auto-rated 1/5 (skipped)</div>",
                    unsafe_allow_html=True,
                )
            else:
                rating = st.slider(
                    "⭐ Rate this song (1–5)",
                    min_value=1, max_value=5, value=4,   # default 4 (liked it)
                    key=f"rating_{idx}_{st.session_state.round_num}",
                )

            st.markdown("<div style='margin-bottom:12px;'></div>",
                        unsafe_allow_html=True)
            user_inputs.append((idx, status, rating))


        st.markdown("<hr class='section-div'>", unsafe_allow_html=True)

        if st.button(
            "📸  Submit Feedback & Capture Next Emotion",
            use_container_width=True,
            type="primary",
        ):
            try:
                with st.spinner("Capturing emotion via EmoNet…"):
                    model   = get_emotion_model()
                    frame, pred = model.capture_and_predict()

                st.image(frame, caption="Post-round webcam frame", channels="RGB", width=260)

                new_v          = pred["valence"]
                new_a          = pred["arousal"]
                new_expression = pred["expression"]

                save_emotion_check(
                    st.session_state.session_id, "after_3_songs",
                    new_v, new_a, new_expression,
                )

                next_state = build_state(new_v, new_a, target_v, target_a)

                rewards      = []
                improvements = []

                for idx, status, rating in user_inputs:
                    row = st.session_state.recommendations.loc[idx]

                    reward, improvement, old_dist, new_dist = calculate_reward(
                        current_v, current_a, new_v, new_a,
                        target_v, target_a, rating, status,
                    )

                    save_recommendation(
                        st.session_state.session_id, row,
                        status, rating, reward, improvement,
                        old_dist, new_dist,
                        st.session_state.last_state,
                        st.session_state.last_action,
                        next_state,
                    )

                    st.session_state.played_songs.add(str(row["track_name"]))
                    st.session_state.recent_features.append([
                        float(row["valence"]),
                        float(row["energy"]),
                        float(row["danceability"]),
                    ])
                    st.session_state.recent_ratings.append(int(rating))
                    rewards.append(reward)
                    improvements.append(improvement)

                batch_reward = float(np.mean(rewards))

                st.session_state.agent.store_transition(
                    st.session_state.last_state,
                    st.session_state.last_action,
                    batch_reward,
                    next_state,
                    done=False,
                )

                # Train SAC — keep result silent from user
                update_info = st.session_state.agent.update(gradient_steps=10)

                # Update session state
                st.session_state.current_v          = new_v
                st.session_state.current_a          = new_a
                st.session_state.current_expression = new_expression
                st.session_state.emotion_history.append((new_v, new_a))
                st.session_state.round_num         += 1
                st.session_state.recommendations    = None
                st.session_state.last_update_info   = update_info

                # Friendly RL toast — no raw debug
                if update_info.get("updated"):
                    st.toast("🧠 AI is learning your preferences…")
                else:
                    st.toast("📊 Collecting experience for the AI…")

                # Auto-generate next round
                st.rerun()

            except Exception as e:
                st.error(str(e))
                st.stop()


# ──────────────────────────────────────────────────────────────
# 4. DASHBOARD
# ──────────────────────────────────────────────────────────────
elif page_key == "Dashboard":
    st.markdown('<div class="page-title">📊 Evaluation Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Performance metrics for the current session</div>', unsafe_allow_html=True)

    hist    = load_recommendations()
    emotions = load_emotion_checks()

    if hist.empty:
        st.warning("No feedback yet. Use the Recommendations page first.")
        st.stop()

    ratings      = hist["rating"].astype(int).tolist()
    success_rate = float((hist["new_distance"] <= 0.30).mean())

    # ── Summary metrics ──────────────────────────────────────
    m1, m2, m3, m4, m5 = st.columns(5)
    for col_m, label, value in [
        (m1, "Precision@5",    f"{precision_at_k(ratings, 5):.3f}"),
        (m2, "NDCG@5",         f"{ndcg_at_k(ratings, 5):.3f}"),
        (m3, "Diversity",      f"{diversity_score(hist):.3f}"),
        (m4, "Cumul. Reward",  f"{hist['reward'].sum():.3f}"),
        (m5, "Success Rate",   f"{success_rate:.2%}"),
    ]:
        with col_m:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{value}</div>
                <div class="metric-label">{label}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Charts row 1 ─────────────────────────────────────────
    ch1, ch2 = st.columns(2)

    with ch1:
        st.markdown("<div style='color:#e8e8ff;font-weight:600;margin-bottom:8px;'>Cumulative Reward</div>", unsafe_allow_html=True)
        fig, ax = _styled_dark_chart()
        ax.plot(hist["reward"].cumsum().values, color="#6c63ff", linewidth=2.2)
        ax.set_xlabel("Recommendation #", color="#8888aa", fontsize=9)
        ax.set_ylabel("Cumulative Reward",  color="#8888aa", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)

    with ch2:
        st.markdown("<div style='color:#e8e8ff;font-weight:600;margin-bottom:8px;'>Mood Improvement per Round</div>", unsafe_allow_html=True)
        fig2, ax2 = _styled_dark_chart()
        ax2.plot(hist["emotion_improvement"].values, color="#27ae60", linewidth=2.2)
        ax2.axhline(0, color="#444466", linewidth=0.6, linestyle="--")
        ax2.set_xlabel("Recommendation #", color="#8888aa", fontsize=9)
        ax2.set_ylabel("Mood Improvement",  color="#8888aa", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig2)

    # ── Charts row 2 ─────────────────────────────────────────
    ch3, ch4 = st.columns(2)

    with ch3:
        st.markdown("<div style='color:#e8e8ff;font-weight:600;margin-bottom:8px;'>Distance to Target</div>", unsafe_allow_html=True)
        fig3, ax3 = _styled_dark_chart()
        ax3.plot(hist["old_distance"].values, color="#e74c3c", linewidth=2.0, label="Before")
        ax3.plot(hist["new_distance"].values, color="#27ae60", linewidth=2.0, label="After")
        ax3.axhline(DISTANCE_THRESHOLD, color="#6c63ff", linewidth=0.8,
                    linestyle="--", label=f"Threshold ({DISTANCE_THRESHOLD})")
        ax3.legend(facecolor="#1a1a2e", labelcolor="#a0a0c8", fontsize=8)
        ax3.set_xlabel("Recommendation #", color="#8888aa", fontsize=9)
        ax3.set_ylabel("Distance",          color="#8888aa", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig3)

    with ch4:
        st.markdown("<div style='color:#e8e8ff;font-weight:600;margin-bottom:8px;'>Genre Distribution</div>", unsafe_allow_html=True)
        genre_counts = hist["genre"].value_counts().head(8)
        fig4, ax4 = _styled_dark_chart()
        bars = ax4.bar(genre_counts.index.astype(str), genre_counts.values,
                       color="#6c63ff", alpha=0.82, width=0.65)
        ax4.tick_params(axis="x", rotation=40, colors="#8888aa", labelsize=8)
        ax4.tick_params(axis="y", colors="#8888aa", labelsize=8)
        ax4.set_xlabel("Genre", color="#8888aa", fontsize=9)
        ax4.set_ylabel("Count", color="#8888aa", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig4)

    # ── Emotion journey ───────────────────────────────────────
    st.markdown("<div style='color:#e8e8ff;font-weight:600;margin:18px 0 6px;'>Emotion Journey</div>", unsafe_allow_html=True)
    st.dataframe(emotions, use_container_width=True)

    st.markdown("<div style='color:#e8e8ff;font-weight:600;margin:18px 0 6px;'>Recommendation History</div>", unsafe_allow_html=True)
    st.dataframe(hist, use_container_width=True)


# ══════════════════════════════════════════════════════════════
# 5. RL EVALUATION PAGE — 8 METRICS
# ══════════════════════════════════════════════════════════════
elif page_key == "RL Evaluation":
    st.markdown('<div class="page-title">🧪 RL Agent Evaluation</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Comprehensive evaluation of the Soft Actor-Critic agent '
        'across all recorded interactions</div>',
        unsafe_allow_html=True,
    )

    hist = load_recommendations()

    if hist.empty:
        st.warning("No data yet. Complete at least one recommendation round first.")
        st.stop()

    # ── Pre-compute all RL signals from the database ──────────
    rewards      = hist["reward"].values
    distances    = hist["new_distance"].values
    old_dists    = hist["old_distance"].values
    improvements = hist["emotion_improvement"].values
    n            = len(hist)
    episodes     = np.arange(1, n + 1)

    # Cumulative reward
    cumulative_reward = np.cumsum(rewards)

    # Moving average reward (window = min(5, n))
    win = min(5, n)
    moving_avg = np.convolve(rewards, np.ones(win) / win, mode="valid")
    ma_x = np.arange(win, n + 1)

    # Success per step (distance < threshold)
    success_flags  = (distances <= DISTANCE_THRESHOLD).astype(int)
    cumul_success  = np.cumsum(success_flags)
    success_rate_t = cumul_success / episodes

    # Emotion distance reduction rate per step
    dist_reduction = old_dists - distances

    # Q-values from stored state/action pairs
    q_values_stored = []
    entropies_stored = []
    for _, row in hist.iterrows():
        try:
            state_list  = json.loads(row["state_json"])
            action_list = json.loads(row["action_json"])
            state_t  = torch.tensor(
                np.array(state_list, dtype=np.float32)
            ).unsqueeze(0).to(st.session_state.agent.device)
            action_t = torch.tensor(
                np.array(action_list, dtype=np.float32)
            ).unsqueeze(0).to(st.session_state.agent.device)
            with torch.no_grad():
                q1  = st.session_state.agent.q1(state_t, action_t).item()
                q2  = st.session_state.agent.q2(state_t, action_t).item()
                # Entropy: 0.5 * sum( log(2πe σ²) )
                mean_a, log_std_a = st.session_state.agent.actor.forward(state_t)
                std_a = log_std_a.exp()
                H = 0.5 * (1.0 + math.log(2 * math.pi)) * std_a.shape[-1] \
                    + 0.5 * log_std_a.sum(dim=1).item()
            q_values_stored.append(float(min(q1, q2)))
            entropies_stored.append(float(H))
        except Exception:
            q_values_stored.append(0.0)
            entropies_stored.append(0.0)

    q_values_stored  = np.array(q_values_stored)
    entropies_stored = np.array(entropies_stored)

    # Separate SAC vs cold-start rewards (cold = first 3 recs per session)
    # Approximate: first 3 rows per session_id are cold-start
    if "session_id" in hist.columns:
        hist["_rank"] = hist.groupby("session_id").cumcount()
        cold_mask = hist["_rank"] < 3
    else:
        cold_mask = np.zeros(n, dtype=bool)
        cold_mask[:min(3, n)] = True
    sac_rewards  = rewards[~cold_mask] if (~cold_mask).any() else np.array([0.0])
    cold_rewards = rewards[cold_mask]  if cold_mask.any()  else np.array([0.0])

    # ── Summary metric cards ──────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    sm1, sm2, sm3, sm4 = st.columns(4)
    for col_s, val, label in [
        (sm1, f"{cumulative_reward[-1]:.3f}",        "Cumulative Reward"),
        (sm2, f"{np.mean(rewards):.3f}",             "Avg Reward / Step"),
        (sm3, f"{success_flags.mean():.1%}",         "Success Rate"),
        (sm4, f"{np.mean(dist_reduction):.3f}",      "Avg Dist Reduction"),
    ]:
        with col_s:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{val}</div>
                <div class="metric-label">{label}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── ROW 1: Metric 1 + Metric 2 ───────────────────────────
    r1c1, r1c2 = st.columns(2)

    # METRIC 1 — Cumulative Reward over Episodes
    with r1c1:
        st.markdown(
            "<div style='color:#e8e8ff;font-weight:700;margin-bottom:6px;'>" \
            "① Cumulative Reward over Episodes</div>"
            "<div style='color:#8888aa;font-size:0.78rem;margin-bottom:10px;'>" \
            "Rising curve = agent successfully maximising long-term reward.</div>",
            unsafe_allow_html=True,
        )
        fig, ax = _styled_dark_chart()
        ax.plot(episodes, cumulative_reward, color="#6c63ff", linewidth=2.2, label="Cumul. Reward")
        ax.fill_between(episodes, cumulative_reward, alpha=0.12, color="#6c63ff")
        # Mark convergence: where slope flattens (std of last 20% < 0.1 * overall std)
        if n >= 10:
            last_slice = cumulative_reward[int(0.8 * n):]
            if np.std(np.diff(last_slice)) < 0.1 * max(np.std(np.diff(cumulative_reward)), 1e-6):
                conv_idx = int(0.8 * n)
                ax.axvline(conv_idx, color="#27ae60", linestyle="--", linewidth=1, label="Convergence")
                ax.legend(facecolor="#1a1a2e", labelcolor="#a0a0c8", fontsize=8)
        ax.set_xlabel("Episode (recommendation step)", color="#8888aa", fontsize=9)
        ax.set_ylabel("Cumulative Reward", color="#8888aa", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)

    # METRIC 2 — Moving Average Reward (Learning Speed + Convergence)
    with r1c2:
        st.markdown(
            "<div style='color:#e8e8ff;font-weight:700;margin-bottom:6px;'>" \
            "② Average Reward per Episode (Moving Avg)</div>"
            "<div style='color:#8888aa;font-size:0.78rem;margin-bottom:10px;'>" \
            f"Window = {win} steps. Plateau = agent converged.</div>",
            unsafe_allow_html=True,
        )
        fig2, ax2 = _styled_dark_chart()
        ax2.bar(episodes, rewards, color="#444466", alpha=0.5, label="Raw reward", width=0.8)
        ax2.plot(ma_x, moving_avg, color="#f39c12", linewidth=2.2, label=f"MA-{win}")
        ax2.axhline(0, color="#555577", linewidth=0.6, linestyle="--")
        ax2.legend(facecolor="#1a1a2e", labelcolor="#a0a0c8", fontsize=8)
        ax2.set_xlabel("Episode", color="#8888aa", fontsize=9)
        ax2.set_ylabel("Reward", color="#8888aa", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig2)

    # ── ROW 2: Metric 3 + Metric 4 ───────────────────────────
    r2c1, r2c2 = st.columns(2)

    # METRIC 3 — Sample Efficiency
    with r2c1:
        st.markdown(
            "<div style='color:#e8e8ff;font-weight:700;margin-bottom:6px;'>" \
            "③ Sample Efficiency</div>"
            "<div style='color:#8888aa;font-size:0.78rem;margin-bottom:10px;'>" \
            "Reward achieved per N interactions. Steeper = more efficient learning.</div>",
            unsafe_allow_html=True,
        )
        fig3, ax3 = _styled_dark_chart()
        # Reward per N samples: cumulative reward / n
        efficiency = cumulative_reward / episodes
        ax3.plot(episodes, efficiency, color="#1abc9c", linewidth=2.2)
        ax3.fill_between(episodes, efficiency, alpha=0.12, color="#1abc9c")
        ax3.set_xlabel("Number of Samples (interactions)", color="#8888aa", fontsize=9)
        ax3.set_ylabel("Avg Reward per Sample", color="#8888aa", fontsize=9)
        # Annotate max efficiency
        peak_idx = int(np.argmax(efficiency))
        ax3.annotate(
            f"Peak: {efficiency[peak_idx]:.3f}",
            xy=(episodes[peak_idx], efficiency[peak_idx]),
            xytext=(episodes[peak_idx], efficiency[peak_idx] * 0.8),
            arrowprops=dict(arrowstyle="->", color="#8888aa"),
            fontsize=8, color="#8888aa",
        )
        plt.tight_layout()
        st.pyplot(fig3)

    # METRIC 4 — Success Rate over Time
    with r2c2:
        st.markdown(
            "<div style='color:#e8e8ff;font-weight:700;margin-bottom:6px;'>" \
            f"④ Success Rate over Episodes (threshold = {DISTANCE_THRESHOLD})</div>"
            "<div style='color:#8888aa;font-size:0.78rem;margin-bottom:10px;'>" \
            "% of episodes where emotion reached target zone. Rising = agent improving.</div>",
            unsafe_allow_html=True,
        )
        fig4, ax4 = _styled_dark_chart()
        ax4.plot(episodes, success_rate_t * 100, color="#27ae60", linewidth=2.2)
        ax4.fill_between(episodes, success_rate_t * 100, alpha=0.12, color="#27ae60")
        ax4.set_ylim(0, 105)
        ax4.set_xlabel("Episode", color="#8888aa", fontsize=9)
        ax4.set_ylabel("Cumulative Success Rate (%)", color="#8888aa", fontsize=9)
        ax4.axhline(50, color="#e74c3c", linestyle="--", linewidth=0.8, label="50% baseline")
        ax4.legend(facecolor="#1a1a2e", labelcolor="#a0a0c8", fontsize=8)
        plt.tight_layout()
        st.pyplot(fig4)

    # ── ROW 3: Metric 5 + Metric 6 ───────────────────────────
    r3c1, r3c2 = st.columns(2)

    # METRIC 5 — Q-value Evolution
    with r3c1:
        st.markdown(
            "<div style='color:#e8e8ff;font-weight:700;margin-bottom:6px;'>" \
            "⑤ Q-value Evolution over Episodes</div>"
            "<div style='color:#8888aa;font-size:0.78rem;margin-bottom:10px;'>" \
            "min(Q1,Q2) for each stored (state,action). Rising = critic learning better value estimates.</div>",
            unsafe_allow_html=True,
        )
        fig5, ax5 = _styled_dark_chart()
        ax5.scatter(episodes, q_values_stored, color="#9b59b6", s=20, alpha=0.7, label="Q-value")
        if n >= 3:
            z = np.polyfit(episodes, q_values_stored, 1)
            trend = np.poly1d(z)(episodes)
            ax5.plot(episodes, trend, color="#e8e8ff", linewidth=1.2,
                     linestyle="--", label="Trend")
        ax5.axhline(0, color="#555577", linewidth=0.5)
        ax5.legend(facecolor="#1a1a2e", labelcolor="#a0a0c8", fontsize=8)
        ax5.set_xlabel("Episode", color="#8888aa", fontsize=9)
        ax5.set_ylabel("Q-value", color="#8888aa", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig5)

    # METRIC 6 — Policy Entropy (Exploration vs Exploitation)
    with r3c2:
        st.markdown(
            "<div style='color:#e8e8ff;font-weight:700;margin-bottom:6px;'>" \
            "⑥ Policy Entropy — Exploration vs Exploitation</div>"
            "<div style='color:#8888aa;font-size:0.78rem;margin-bottom:10px;'>" \
            "Higher entropy = more exploration. SAC keeps entropy > 0 intentionally (α term).</div>",
            unsafe_allow_html=True,
        )
        fig6, ax6 = _styled_dark_chart()
        ax6.plot(episodes, entropies_stored, color="#e67e22", linewidth=2.0)
        ax6.fill_between(episodes, entropies_stored, alpha=0.12, color="#e67e22")
        if entropies_stored.mean() != 0:
            ax6.axhline(
                entropies_stored.mean(), color="#f39c12",
                linestyle="--", linewidth=0.9, label=f"Mean: {entropies_stored.mean():.2f}"
            )
            ax6.legend(facecolor="#1a1a2e", labelcolor="#a0a0c8", fontsize=8)
        ax6.set_xlabel("Episode", color="#8888aa", fontsize=9)
        ax6.set_ylabel("Policy Entropy H(π)", color="#8888aa", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig6)

    # ── ROW 4: Metric 7 + Metric 8 ───────────────────────────
    r4c1, r4c2 = st.columns(2)

    # METRIC 7 — Emotion Distance Reduction Rate
    with r4c1:
        st.markdown(
            "<div style='color:#e8e8ff;font-weight:700;margin-bottom:6px;'>" \
            "⑦ Emotion Distance Reduction Rate</div>"
            "<div style='color:#8888aa;font-size:0.78rem;margin-bottom:10px;'>" \
            "How much the agent moves emotion toward target each episode. "
            "Positive = moving closer.</div>",
            unsafe_allow_html=True,
        )
        fig7, ax7 = _styled_dark_chart()
        colors_bar = ["#27ae60" if v >= 0 else "#e74c3c" for v in dist_reduction]
        ax7.bar(episodes, dist_reduction, color=colors_bar, alpha=0.85, width=0.8)
        ax7.axhline(0, color="#e8e8ff", linewidth=0.6)
        # Moving average
        if n >= win:
            ma_dr = np.convolve(dist_reduction, np.ones(win) / win, mode="valid")
            ax7.plot(np.arange(win, n + 1), ma_dr,
                     color="#f39c12", linewidth=1.5, label=f"MA-{win}")
            ax7.legend(facecolor="#1a1a2e", labelcolor="#a0a0c8", fontsize=8)
        ax7.set_xlabel("Episode", color="#8888aa", fontsize=9)
        ax7.set_ylabel("Δ Distance (positive = improvement)", color="#8888aa", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig7)

    # METRIC 8 — SAC vs Cold-Start Reward Distribution
    with r4c2:
        st.markdown(
            "<div style='color:#e8e8ff;font-weight:700;margin-bottom:6px;'>" \
            "⑧ Reward Distribution: SAC vs Cold-Start</div>"
            "<div style='color:#8888aa;font-size:0.78rem;margin-bottom:10px;'>" \
            "SAC rewards should be higher than cold-start, showing the agent outperforms "
            "the baseline heuristic.</div>",
            unsafe_allow_html=True,
        )
        fig8, ax8 = _styled_dark_chart()
        if len(cold_rewards) > 0 and len(sac_rewards) > 0:
            ax8.hist(cold_rewards, bins=max(5, len(cold_rewards)//2),
                     color="#2d9cdb", alpha=0.7, label=f"Cold-Start (n={len(cold_rewards)})",
                     density=True)
            ax8.hist(sac_rewards, bins=max(5, len(sac_rewards)//2),
                     color="#6c63ff", alpha=0.7, label=f"SAC (n={len(sac_rewards)})",
                     density=True)
            ax8.axvline(cold_rewards.mean(), color="#2d9cdb",
                        linestyle="--", linewidth=1.2,
                        label=f"Cold mean: {cold_rewards.mean():.3f}")
            ax8.axvline(sac_rewards.mean(), color="#9b59b6",
                        linestyle="--", linewidth=1.2,
                        label=f"SAC mean: {sac_rewards.mean():.3f}")
        else:
            ax8.text(0.5, 0.5, "Need both SAC\n& Cold-Start data",
                     ha="center", va="center", color="#8888aa",
                     transform=ax8.transAxes, fontsize=10)
        ax8.legend(facecolor="#1a1a2e", labelcolor="#a0a0c8", fontsize=7)
        ax8.set_xlabel("Reward", color="#8888aa", fontsize=9)
        ax8.set_ylabel("Density", color="#8888aa", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig8)

    # ── METRIC 9 — State Visitation Heatmap ──────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        "<div style='color:#e8e8ff;font-weight:700;margin-bottom:6px;font-size:1.05rem;'>" \
        "⑨ State Visitation Heatmap — VA Space Coverage</div>"
        "<div style='color:#8888aa;font-size:0.78rem;margin-bottom:12px;'>" \
        "Which emotional states the agent visits frequently (🔴 hot) vs never visits (🔵 dark dead zones). "
        "Good coverage = agent explores the full Valence-Arousal space, not stuck in loops.</div>",
        unsafe_allow_html=True,
    )

    # Collect all emotion VA points from DB (emotion_checks + initial states from sessions)
    emotions_df = load_emotion_checks()
    va_points = []
    if not emotions_df.empty and "valence" in emotions_df.columns and "arousal" in emotions_df.columns:
        va_points = list(zip(
            emotions_df["valence"].dropna().tolist(),
            emotions_df["arousal"].dropna().tolist()
        ))

    # Also pull from recommendations new_distance chain (state_json)
    for _, row in hist.iterrows():
        try:
            s = json.loads(row["state_json"])
            # state[0]=current_v, state[1]=current_a (in [-1,1] VA space)
            va_points.append((float(s[0]), float(s[1])))
        except Exception:
            pass

    if len(va_points) < 2:
        st.info("Not enough data for heatmap yet — complete a few more recommendation rounds.")
    else:
        pts = np.array(va_points)
        # Clamp to [-1, 1]
        pts = np.clip(pts, -1.0, 1.0)

        hmap_col, stats_col = st.columns([3, 1], gap="large")

        with hmap_col:
            heatmap, xedges, yedges = np.histogram2d(
                pts[:, 0], pts[:, 1],
                bins=10,
                range=[[-1.0, 1.0], [-1.0, 1.0]]
            )

            fig9, ax9 = plt.subplots(figsize=(6.5, 6))
            fig9.patch.set_facecolor("#0d0d1a")
            ax9.set_facecolor("#0d0d1a")

            im9 = ax9.imshow(
                heatmap.T,
                origin="lower",
                extent=[-1, 1, -1, 1],
                cmap="YlOrRd",
                aspect="auto",
                vmin=0,
            )
            cbar = plt.colorbar(im9, ax=ax9)
            cbar.set_label("Visit Frequency", color="#8888aa", fontsize=9)
            cbar.ax.yaxis.set_tick_params(color="#8888aa")
            plt.setp(cbar.ax.yaxis.get_ticklabels(), color="#8888aa", fontsize=8)

            # Shade never-visited cells in dark blue
            X9 = np.linspace(-1, 1, 10)
            Y9 = np.linspace(-1, 1, 10)
            never9 = (heatmap.T == 0).astype(float)
            ax9.contourf(
                X9, Y9, never9,
                levels=[0.5, 1.5],
                colors=["#0a0a30"],
                alpha=0.75,
            )

            # 3×3 zone grid lines
            for v_line in [-1/3, 1/3]:
                ax9.axvline(x=v_line, color="#2a2a44", linewidth=0.9, linestyle="--")
            for a_line in [-1/3, 1/3]:
                ax9.axhline(y=a_line, color="#2a2a44", linewidth=0.9, linestyle="--")
            ax9.axvline(x=0, color="#33334a", linewidth=0.4)
            ax9.axhline(y=0, color="#33334a", linewidth=0.4)

            # Zone labels
            zone_labels = [
                (-0.67,  0.67, "TENSE"),   (0.0,  0.67, "ALERT"),   (0.67,  0.67, "EXCITED"),
                (-0.67,  0.0,  "SAD"),     (0.0,  0.0,  "NEUTRAL"), (0.67,  0.0,  "HAPPY"),
                (-0.67, -0.67, "DEPRESSED"),(0.0, -0.67, "CALM"),   (0.67, -0.67, "CONTENT"),
            ]
            for vx, ay, lbl in zone_labels:
                ax9.text(vx, ay, lbl, ha="center", va="center",
                         fontsize=6.5, color="#aaaacc", fontweight="600")

            # Mark target emotion
            tv9 = st.session_state.get("target_v", 0.6)
            ta9 = st.session_state.get("target_a", 0.2)
            ax9.plot(tv9, ta9, "g*", markersize=18, label="Target", zorder=10)

            # Mark trajectory arrow from first → last point
            if len(pts) >= 2:
                ax9.annotate("",
                    xy=(pts[-1, 0], pts[-1, 1]),
                    xytext=(pts[0, 0], pts[0, 1]),
                    arrowprops=dict(arrowstyle="->", color="#6c63ff", lw=1.8),
                    zorder=9,
                )

            ax9.set_xlim(-1.05, 1.05)
            ax9.set_ylim(-1.05, 1.05)
            ax9.set_xlabel("← Negative Valence  |  Positive Valence →",
                           color="#8888aa", fontsize=9)
            ax9.set_ylabel("← Low Arousal  |  High Arousal →",
                           color="#8888aa", fontsize=9)
            ax9.set_title(
                "State Visitation Heatmap\n"
                "🔴 Red = Over-visited (stuck)   |   🔵 Dark = Dead zone (never visited)",
                color="#e8e8ff", fontsize=9.5,
            )
            ax9.tick_params(colors="#8888aa")
            for sp in ax9.spines.values():
                sp.set_color("#222240")
            ax9.legend(facecolor="#1a1a2e", labelcolor="#a0a0c8", fontsize=8)

            plt.tight_layout(pad=0.4)
            st.pyplot(fig9)

        with stats_col:
            total_cells   = 10 * 10
            visited_cells = int((heatmap > 0).sum())
            over_visited  = int((heatmap > heatmap[heatmap > 0].mean() * 2).sum()) if visited_cells > 0 else 0
            dead_zones    = total_cells - visited_cells
            coverage_pct  = visited_cells / total_cells * 100

            st.markdown("<br>", unsafe_allow_html=True)
            for label, val, help_txt, color in [
                ("Coverage",       f"{coverage_pct:.1f}%",
                 "% of VA grid cells visited at least once", "#6c63ff"),
                ("Cells Visited",  f"{visited_cells} / {total_cells}",
                 "Out of a 10×10 grid", "#27ae60"),
                ("Over-visited",   str(over_visited),
                 "Cells visited >2× avg frequency (stuck zones)", "#e74c3c"),
                ("Dead Zones",     str(dead_zones),
                 "Cells never visited — unexplored VA regions", "#f39c12"),
                ("Total States",   str(len(va_points)),
                 "Total emotion snapshots recorded", "#8888aa"),
            ]:
                st.markdown(f"""
                <div style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.09);
                            border-radius:12px;padding:12px 14px;margin-bottom:10px;text-align:center;">
                    <div style="font-size:1.25rem;font-weight:800;color:{color};">{val}</div>
                    <div style="font-size:0.68rem;color:#8888aa;text-transform:uppercase;
                                letter-spacing:0.08em;margin-top:3px;">{label}</div>
                    <div style="font-size:0.65rem;color:#555577;margin-top:3px;">{help_txt}</div>
                </div>
                """, unsafe_allow_html=True)

            # Interpretation badge
            if coverage_pct >= 60:
                badge_color = "#27ae60"
                badge_text  = "✅ Good Coverage"
                badge_msg   = "Agent explores VA space well"
            elif coverage_pct >= 30:
                badge_color = "#f39c12"
                badge_text  = "⚠️ Partial Coverage"
                badge_msg   = "Some regions never visited"
            else:
                badge_color = "#e74c3c"
                badge_text  = "❌ Poor Coverage"
                badge_msg   = "Agent stuck — needs more exploration noise"

            st.markdown(f"""
            <div style="background:rgba({','.join(str(int(badge_color.lstrip('#')[i:i+2], 16)) for i in (0,2,4))},0.15);
                        border:1px solid {badge_color};border-radius:12px;
                        padding:12px 14px;text-align:center;margin-top:6px;">
                <div style="color:{badge_color};font-weight:700;font-size:0.85rem;">{badge_text}</div>
                <div style="color:#8888aa;font-size:0.72rem;margin-top:4px;">{badge_msg}</div>
            </div>
            """, unsafe_allow_html=True)

    # ── Interpretation summary ────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div style="background:rgba(108,99,255,0.07);border:1px solid rgba(108,99,255,0.25);
                border-radius:14px;padding:20px 24px;">
        <div style="font-size:0.72rem;letter-spacing:0.12em;font-weight:700;
                    color:#6c63ff;text-transform:uppercase;margin-bottom:12px;">
            Metric Interpretation Guide
        </div>
        <div style="display:grid;grid-template-columns:repeat(2,1fr);gap:10px;
                    font-size:0.80rem;color:#a0a0c8;">
            <div>① <b style="color:#e8e8ff;">Cumulative Reward</b> — Should rise monotonically. Plateau = convergence.</div>
            <div>② <b style="color:#e8e8ff;">Moving Avg Reward</b> — Smoothed trend. Stable positive = learning succeeded.</div>
            <div>③ <b style="color:#e8e8ff;">Sample Efficiency</b> — Higher avg reward/sample = agent learns faster.</div>
            <div>④ <b style="color:#e8e8ff;">Success Rate</b> — % reaching target emotion. Should grow over episodes.</div>
            <div>⑤ <b style="color:#e8e8ff;">Q-value Evolution</b> — Rising Q = critic improving its value predictions.</div>
            <div>⑥ <b style="color:#e8e8ff;">Policy Entropy</b> — SAC keeps this > 0 to balance exploration/exploitation.</div>
            <div>⑦ <b style="color:#e8e8ff;">Dist Reduction Rate</b> — Positive bars = agent moving emotion toward target.</div>
            <div>⑧ <b style="color:#e8e8ff;">SAC vs Cold-Start</b> — SAC distribution should shift right (higher rewards).</div>
            <div style="grid-column:1/-1;">⑨ <b style="color:#e8e8ff;">State Visitation Heatmap</b> — Red zones = agent stuck revisiting same states. Dark zones = unexplored VA regions. Goal: broad warm coverage across the full grid with no large dead zones.</div>
        </div>
    </div>
    """, unsafe_allow_html=True)