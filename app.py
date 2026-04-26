import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import torch

from utils import (
    TARGET_EMOTIONS,
    load_dataset,
    target_to_va,
    euclidean_distance,
    calculate_reward,
    precision_at_k,
    ndcg_at_k,
    diversity_score,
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
DISTANCE_THRESHOLD = 0.25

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
        ["🔐  Login", "🎭  Capture Emotion", "🎵  Recommendations", "📊  Dashboard"],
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
    progress     = float(np.clip(1.0 - (mood_dist / initial_dist), 0.0, 1.0))

    # ── Stopping condition ───────────────────────────────────
    if mood_dist < DISTANCE_THRESHOLD and st.session_state.round_num > 0:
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

            status = st.radio(
                "Listening status",
                ["Played fully", "Played partially", "Skipped early"],
                key=f"status_{idx}_{st.session_state.round_num}",
                horizontal=True,
                label_visibility="collapsed",
            )
            rating = st.slider(
                "Rating",
                min_value=1, max_value=5, value=3,
                key=f"rating_{idx}_{st.session_state.round_num}",
                label_visibility="collapsed",
            )
            st.markdown("<div style='margin-bottom:2px;'></div>", unsafe_allow_html=True)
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