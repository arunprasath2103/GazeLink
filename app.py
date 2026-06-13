"""
app.py
──────
Gazelink — Webcam-based AAC (Augmentative & Alternative Communication) System
=============================================================================

Run with:
    streamlit run app.py

Pages:
  🏠 Home         — Overview and quick start
  👁️ Eye Tracking  — Live webcam with gaze detection overlay
  💬 Communicate   — Symbol board, quick phrases, custom text + TTS
  ⌨️  Keyboard      — Gaze-friendly on-screen alphabet keyboard
  ⚙️  Settings      — Language, dwell time, camera, theme
"""

# ─── Standard imports ────────────────────────────────────────────────────────
import time
import threading
import queue
from collections import deque

import cv2
import numpy as np
import streamlit as st

# ─── Gazelink modules ────────────────────────────────────────────────────────
from gaze_engine import GazeTracker
from tts_engine import speak, LANGUAGES
from cursor_control import CursorController, CursorConfig
from communication_data import SYMBOL_CATEGORIES, QUICK_PHRASES, ALPHABET, NUMBERS

# ─── streamlit-webrtc (for live webcam stream) ───────────────────────────────
try:
    from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration
    import av
    WEBRTC_AVAILABLE = True
except ImportError:
    WEBRTC_AVAILABLE = False


# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Gazelink — Eye-Gaze AAC",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ══════════════════════════════════════════════════════════════════════════════
# GLOBAL CSS STYLING
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<style>
/* ── Global ─────────────────────────────────────────────── */
:root {
    --accent:    #00C9A7;
    --accent2:   #4F8EF7;
    --danger:    #FF4757;
    --bg-card:   #1E2130;
    --bg-dark:   #151824;
    --text-main: #E8ECF0;
}

body { background-color: var(--bg-dark); }

/* ── Sidebar ─────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0F111A 0%, #1A1D2E 100%);
    border-right: 2px solid #2A2D45;
}

/* ── Buttons ─────────────────────────────────────────────── */
.stButton>button {
    background: linear-gradient(135deg, #1E2130, #252840);
    color: #E8ECF0;
    border: 1px solid #3A3F5C;
    border-radius: 12px;
    font-size: 14px;
    transition: all 0.2s ease;
    padding: 0.5rem 1rem;
}
.stButton>button:hover {
    background: linear-gradient(135deg, #00C9A7, #4F8EF7);
    border-color: #00C9A7;
    color: #fff;
    transform: translateY(-1px);
    box-shadow: 0 4px 15px rgba(0,201,167,0.3);
}

/* ── Symbol buttons (large, for communication board) ─────── */
.symbol-btn {
    background: #1E2130;
    border: 2px solid #3A3F5C;
    border-radius: 16px;
    padding: 14px 8px;
    text-align: center;
    cursor: pointer;
    transition: all 0.2s;
    width: 100%;
    color: #E8ECF0;
}
.symbol-btn:hover {
    border-color: #00C9A7;
    background: #252840;
    box-shadow: 0 0 12px rgba(0,201,167,0.4);
}
.symbol-emoji { font-size: 2.4rem; display: block; line-height: 1.2; }
.symbol-label { font-size: 0.75rem; color: #AAB2C4; margin-top: 4px; }

/* ── Cards ───────────────────────────────────────────────── */
.gl-card {
    background: var(--bg-card);
    border: 1px solid #2A2D45;
    border-radius: 16px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
}

/* ── Gaze direction display ──────────────────────────────── */
.gaze-direction {
    font-size: 3rem;
    text-align: center;
    padding: 0.5rem;
    border-radius: 12px;
    background: #252840;
    border: 2px solid #3A3F5C;
    margin: 0.5rem 0;
}

/* ── Speech output area ──────────────────────────────────── */
.speech-output {
    background: #0F111A;
    border: 2px solid #00C9A7;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    font-size: 1.1rem;
    color: #E8ECF0;
    min-height: 70px;
    word-wrap: break-word;
}

/* ── Status badge ────────────────────────────────────────── */
.badge-ok   { color: #00C9A7; font-weight: 700; }
.badge-warn { color: #FFD700; font-weight: 700; }
.badge-err  { color: #FF4757; font-weight: 700; }

/* ── Section headers ─────────────────────────────────────── */
.section-header {
    font-size: 1.3rem;
    font-weight: 700;
    color: #00C9A7;
    border-bottom: 2px solid #2A2D45;
    padding-bottom: 0.4rem;
    margin-bottom: 1rem;
}

/* ── Keyboard keys ───────────────────────────────────────── */
.key-btn {
    background: #252840;
    border: 1px solid #3A3F5C;
    border-radius: 8px;
    color: #E8ECF0;
    font-size: 1rem;
    font-weight: 600;
    padding: 10px;
    text-align: center;
    cursor: pointer;
    width: 100%;
    transition: background 0.15s;
}
.key-btn:hover { background: #00C9A7; color: #000; }

/* ── Tip box ─────────────────────────────────────────────── */
.tip-box {
    background: rgba(79,142,247,0.1);
    border-left: 4px solid #4F8EF7;
    border-radius: 0 8px 8px 0;
    padding: 0.6rem 1rem;
    font-size: 0.85rem;
    color: #AAB2C4;
    margin: 0.5rem 0;
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE INITIALISATION
# ══════════════════════════════════════════════════════════════════════════════

def init_state():
    """Ensure all session state keys exist with sensible defaults."""
    defaults = {
        "current_page":    "🏠 Home",
        "speech_text":     "",              # Text in the speech output box
        "typed_text":      "",              # Text built via keyboard
        "history":         [],              # List of spoken phrases
        "lang":            "en",
        "dwell_time":      1.5,             # Seconds of gaze to trigger selection
        "last_gaze_dir":   "CENTER",
        "gaze_tracker":    None,
        "usage_counts":    {},              # symbol label -> count
        "session_start":   time.time(),
        "cursor_enabled":  False,
        "cursor_ctrl":     None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR NAVIGATION
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding:1rem 0 0.5rem'>
        <span style='font-size:2.8rem'>👁️</span>
        <h2 style='color:#00C9A7; margin:0; font-size:1.6rem'>Gazelink</h2>
        <p style='color:#666; font-size:0.75rem; margin:0'>Eye-Gaze AAC System</p>
    </div>
    <hr style='border-color:#2A2D45; margin:0.8rem 0'>
    """, unsafe_allow_html=True)

    pages = [
        "🏠 Home",
        "👁️ Eye Tracking",
        "💬 Communicate",
        "⌨️ Keyboard",
        "⚙️ Settings",
    ]
    page = st.radio("Navigate", pages, label_visibility="collapsed",
                    key="nav_radio")
    st.session_state.current_page = page

    # ── Current gaze direction (live indicator) ───────────────────────
    st.markdown("<hr style='border-color:#2A2D45; margin:0.6rem 0'>",
                unsafe_allow_html=True)
    dir_emoji = {
        "CENTER":    "🎯",
        "LEFT":      "⬅️",
        "RIGHT":     "➡️",
        "UP":        "⬆️",
        "DOWN":      "⬇️",
        "UP-LEFT":   "↖️",
        "UP-RIGHT":  "↗️",
        "DOWN-LEFT": "↙️",
        "DOWN-RIGHT":"↘️",
    }
    gdir = st.session_state.get("last_gaze_dir", "CENTER")
    st.markdown(
        f"<div style='text-align:center'>"
        f"<small style='color:#666'>Last gaze</small><br>"
        f"<span style='font-size:1.8rem'>{dir_emoji.get(gdir,'👁️')}</span> "
        f"<code style='color:#00C9A7'>{gdir}</code>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # ── Quick-speak phrases ───────────────────────────────────────────
    st.markdown("<hr style='border-color:#2A2D45; margin:0.6rem 0'>",
                unsafe_allow_html=True)
    st.markdown("<p style='color:#AAB2C4; font-size:0.8rem; margin:0'>⚡ Quick Phrases</p>",
                unsafe_allow_html=True)
    for phrase in QUICK_PHRASES[:5]:
        if st.button(phrase, key=f"qp_{phrase}", use_container_width=True):
            st.session_state.speech_text = phrase
            speak(phrase, st.session_state.lang)
            st.session_state.history.append({"text": phrase, "time": time.strftime("%H:%M")})

    # ── Session info ──────────────────────────────────────────────────
    st.markdown("<hr style='border-color:#2A2D45; margin:0.6rem 0'>",
                unsafe_allow_html=True)
    elapsed = int(time.time() - st.session_state.session_start)
    mins, secs = divmod(elapsed, 60)
    phrases_spoken = len(st.session_state.history)
    st.markdown(
        f"<div style='font-size:0.75rem; color:#555; text-align:center'>"
        f"Session: {mins:02d}:{secs:02d} &nbsp;|&nbsp; Phrases: {phrases_spoken}"
        f"</div>",
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# HELPER: Speech output widget
# ══════════════════════════════════════════════════════════════════════════════

def render_speech_box(label: str = "💬 Speech Output"):
    """Show the current speech text and a Speak button."""
    st.markdown(f"<div class='section-header'>{label}</div>", unsafe_allow_html=True)
    text = st.session_state.speech_text
    st.markdown(
        f"<div class='speech-output'>"
        f"{'<em style=\"color:#444\">Select a symbol or type text…</em>' if not text else text}"
        f"</div>",
        unsafe_allow_html=True,
    )
    col1, col2, col3 = st.columns([3, 2, 2])
    with col1:
        if st.button("🔊 Speak", key="speak_main", use_container_width=True,
                     disabled=not bool(text)):
            speak(text, st.session_state.lang)
            st.session_state.history.append(
                {"text": text, "time": time.strftime("%H:%M")}
            )
    with col2:
        if st.button("🗑️ Clear", key="clear_main", use_container_width=True):
            st.session_state.speech_text = ""
            st.rerun()
    with col3:
        if st.button("📋 Copy", key="copy_main", use_container_width=True):
            st.toast("Text copied to clipboard! (use Ctrl+C in the text box)")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1: HOME
# ══════════════════════════════════════════════════════════════════════════════

def page_home():
    st.markdown("""
    <div style='text-align:center; padding:1.5rem 0'>
        <span style='font-size:4rem'>👁️</span>
        <h1 style='color:#00C9A7; margin:0.3rem 0; font-size:2.4rem'>
            Welcome to Gazelink
        </h1>
        <p style='color:#AAB2C4; font-size:1.1rem; max-width:600px; margin:0 auto'>
            Low-cost AI-powered AAC — communicate using just your eyes and a webcam.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Feature cards ─────────────────────────────────────────────────────────
    cols = st.columns(3)
    features = [
        ("👁️", "Eye Tracking",
         "MediaPipe Face Mesh tracks your iris in real time — no IR hardware needed."),
        ("💬", "Symbol Board",
         "6 categories × 8 symbols. Select a symbol to build speech instantly."),
        ("🔊", "AI Voice",
         "Google TTS converts text to natural speech in 10+ languages."),
    ]
    for col, (icon, title, desc) in zip(cols, features):
        with col:
            st.markdown(
                f"<div class='gl-card' style='text-align:center'>"
                f"<div style='font-size:2.5rem'>{icon}</div>"
                f"<h3 style='color:#00C9A7; margin:0.4rem 0'>{title}</h3>"
                f"<p style='color:#AAB2C4; font-size:0.88rem'>{desc}</p>"
                f"</div>",
                unsafe_allow_html=True,
            )

    st.markdown("---")

    # ── Quick-start guide ──────────────────────────────────────────────────────
    st.markdown("<div class='section-header'>🚀 Quick Start</div>",
                unsafe_allow_html=True)
    steps = [
        ("1", "Allow webcam access", "When prompted by the browser, click **Allow**."),
        ("2", "Go to 👁️ Eye Tracking", "Start the webcam stream and verify your face is detected."),
        ("3", "Open 💬 Communicate",   "Pick a category, then tap a symbol to queue its phrase."),
        ("4", "Press 🔊 Speak",         "Gazelink reads the phrase aloud using Google TTS."),
        ("5", "Use ⌨️ Keyboard",        "Spell custom words letter by letter."),
    ]
    for num, title, body in steps:
        st.markdown(
            f"<div class='gl-card' style='display:flex; gap:1rem; align-items:flex-start'>"
            f"<div style='background:#00C9A7; color:#000; border-radius:50%; "
            f"width:32px; height:32px; display:flex; align-items:center; "
            f"justify-content:center; font-weight:700; flex-shrink:0'>{num}</div>"
            f"<div><strong style='color:#E8ECF0'>{title}</strong><br>"
            f"<span style='color:#AAB2C4; font-size:0.88rem'>{body}</span></div>"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # ── Tech stack info ────────────────────────────────────────────────────────
    st.markdown("<div class='section-header'>⚙️ Under the Hood</div>",
                unsafe_allow_html=True)
    tech_cols = st.columns(4)
    tech = [
        ("🧠", "MediaPipe", "Face Mesh + iris landmarks"),
        ("🖼️", "OpenCV",    "Frame capture & processing"),
        ("🔊", "gTTS",      "Google Text-to-Speech"),
        ("🌐", "Streamlit", "Web interface"),
    ]
    for col, (icon, name, desc) in zip(tech_cols, tech):
        with col:
            st.markdown(
                f"<div class='gl-card' style='text-align:center; padding:0.8rem'>"
                f"<div style='font-size:1.8rem'>{icon}</div>"
                f"<strong style='color:#E8ECF0'>{name}</strong><br>"
                f"<small style='color:#666'>{desc}</small>"
                f"</div>",
                unsafe_allow_html=True,
            )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2: EYE TRACKING (live webcam)
# ══════════════════════════════════════════════════════════════════════════════

def page_eye_tracking():
    st.markdown("<div class='section-header'>👁️ Live Eye Tracking & Cursor Control</div>",
                unsafe_allow_html=True)

    st.markdown("""
    <div class='tip-box'>
        💡 <strong>Tips:</strong> Sit 40–70 cm from the camera · Good lighting ·
        Enable <strong>Cursor Control</strong> below to move the mouse with your eyes ·
        <strong>Blink both eyes</strong> briefly to click.
    </div>
    """, unsafe_allow_html=True)

    # ── Cursor control panel ───────────────────────────────────────────────────
    with st.expander("🖱️ Cursor Control Settings", expanded=True):

        # Hotkey hint
        st.markdown(
            "<div class='tip-box'>"
            "⌨️ <strong>Hotkey:</strong> Press "
            "<kbd style='background:#252840; border:1px solid #3A3F5C; "
            "border-radius:4px; padding:1px 6px; font-family:monospace'>Ctrl + G</kbd>"
            " at any time to <strong>toggle cursor on/off</strong> without touching the UI."
            "</div>",
            unsafe_allow_html=True,
        )

        cc_col1, cc_col2, cc_col3 = st.columns([2, 2, 2])
        with cc_col1:
            cursor_on = st.toggle(
                "Enable cursor control",
                value=st.session_state.cursor_enabled,
                key="cursor_toggle",
                help="Moves the OS mouse cursor according to your gaze direction."
            )
            blink_click = st.toggle("Blink to click", value=True, key="blink_click_toggle",
                                    help="A brief double-eye blink fires a left mouse click.")
            movement_mode = st.selectbox(
                "Movement mode",
                options=["velocity", "position"],
                index=0,
                key="cursor_mode",
                help=(
                    "Velocity: gaze direction = cursor speed — "
                    "cursor keeps moving until you look centre. Reaches screen edges easily.\n"
                    "Position: gaze maps directly to screen coordinates (old mode)."
                ),
            )
        with cc_col2:
            max_speed = st.slider(
                "Max speed (px/s)", 200, 3000, 1200, 100,
                key="cursor_max_speed",
                help="Velocity mode: how fast the cursor moves when looking to the edge.",
            )
            vel_dead_zone = st.slider(
                "Dead zone", 0.0, 0.30, 0.10, 0.01,
                key="cursor_vel_deadzone",
                help="Velocity mode: gaze must exceed this before cursor starts moving.",
            )
        with cc_col3:
            blink_cool = st.slider("Blink cooldown (s)", 0.5, 3.0, 1.2, 0.1,
                                    key="blink_cooldown",
                                    help="Minimum seconds between blink-clicks.")
            speed_exp = st.slider(
                "Speed curve", 1.0, 3.0, 1.6, 0.1,
                key="cursor_speed_exp",
                help="1 = linear speed, higher = slow near centre / fast near edges.",
            )

        # Start / stop cursor controller
        ctrl: CursorController = st.session_state.cursor_ctrl
        if cursor_on and not st.session_state.cursor_enabled:
            cfg = CursorConfig(
                movement_mode=movement_mode,
                max_speed_px=float(max_speed),
                velocity_dead_zone=vel_dead_zone,
                speed_exponent=speed_exp,
                blink_click_enabled=blink_click,
                blink_cooldown=blink_cool,
            )
            ctrl = CursorController(config=cfg)
            ctrl.start()
            st.session_state.cursor_ctrl    = ctrl
            st.session_state.cursor_enabled = True
            st.toast("🖱️ Cursor ON — look to move · Ctrl+G to pause!")

        elif not cursor_on and st.session_state.cursor_enabled:
            if ctrl:
                ctrl.stop()
            st.session_state.cursor_ctrl    = None
            st.session_state.cursor_enabled = False
            st.toast("🖱️ Cursor control OFF")

        # Live status
        if st.session_state.cursor_enabled and st.session_state.cursor_ctrl:
            ctrl = st.session_state.cursor_ctrl
            active_label = "✅ Active" if ctrl.is_active else "⏸ Paused — press Ctrl+G to resume"
            active_color = "#00C9A7" if ctrl.is_active else "#FFD700"
            st.markdown(
                f"<div style='color:{active_color}; font-size:0.85rem; margin-top:0.3rem'>"
                f"{active_label} &nbsp;|&nbsp; "
                f"Mode: <strong>{ctrl.cfg.movement_mode}</strong> &nbsp;|&nbsp; "
                f"Clicks fired: <strong>{ctrl.clicks_fired}</strong>"
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<div style='color:#555; font-size:0.85rem; margin-top:0.3rem'>"
                "⏸ Cursor control is off"
                "</div>",
                unsafe_allow_html=True,
            )

    left_col, right_col = st.columns([3, 1])

    with right_col:
        st.markdown("<div class='section-header' style='font-size:1rem'>📊 Live Data</div>",
                    unsafe_allow_html=True)
        gaze_x_display  = st.empty()
        gaze_y_display  = st.empty()
        direction_badge = st.empty()
        blink_badge     = st.empty()
        fps_display     = st.empty()

        st.markdown("---")
        st.markdown("<div class='section-header' style='font-size:1rem'>🎯 Gaze Map</div>",
                    unsafe_allow_html=True)
        gaze_map = st.empty()

        st.markdown("---")
        st.markdown("""
        <div class='gl-card'>
        <strong style='color:#00C9A7'>Legend</strong><br><br>
        🟢 Green dot = iris centre<br>
        🟡 Yellow box = eye open<br>
        🔵 Blue box = blink detected<br><br>
        <strong style='color:#FFD700'>Blink to click:</strong><br>
        Close both eyes briefly (0.08s–0.6s)
        </div>
        """, unsafe_allow_html=True)

    with left_col:
        if WEBRTC_AVAILABLE:
            _run_webrtc_tracker(direction_badge, gaze_x_display,
                                gaze_y_display, blink_badge, fps_display, gaze_map)
        else:
            _run_opencv_tracker(direction_badge, gaze_x_display,
                                gaze_y_display, blink_badge, fps_display, gaze_map)


# ── WebRTC video processor ────────────────────────────────────────────────────

class GazeVideoProcessor(VideoProcessorBase):
    """
    Plugs into streamlit-webrtc.
    Each incoming video frame is processed by GazeTracker and returned annotated.
    """
    def __init__(self):
        self.tracker  = GazeTracker(smooth_factor=0.35)
        self.gaze     = None   # Latest GazeData — readable from outside
        self._lock    = threading.Lock()

    def recv(self, frame: "av.VideoFrame") -> "av.VideoFrame":
        img = frame.to_ndarray(format="bgr24")
        annotated, gaze = self.tracker.process_frame(img)
        with self._lock:
            self.gaze = gaze
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    def get_gaze(self):
        with self._lock:
            return self.gaze


def _run_webrtc_tracker(direction_badge, gaze_x_display, gaze_y_display,
                        blink_badge, fps_display, gaze_map):
    """Start the WebRTC stream and update sidebar stats."""
    RTC_CONFIG = RTCConfiguration(
        {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
    )
    ctx = webrtc_streamer(
        key="gazelink-tracker",
        video_processor_factory=GazeVideoProcessor,
        rtc_configuration=RTC_CONFIG,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

    if ctx.video_processor:
        # Poll latest gaze data while the stream is active
        while ctx.state.playing:
            gaze = ctx.video_processor.get_gaze()
            if gaze:
                st.session_state.last_gaze_dir = gaze.direction
                # Feed cursor controller
                ctrl = st.session_state.get("cursor_ctrl")
                if ctrl and st.session_state.get("cursor_enabled"):
                    ctrl.update_gaze(gaze)
                dir_emoji_map = {
                    "CENTER": "🎯", "LEFT": "⬅️", "RIGHT": "➡️",
                    "UP": "⬆️", "DOWN": "⬇️",
                    "UP-LEFT": "↖️", "UP-RIGHT": "↗️",
                    "DOWN-LEFT": "↙️", "DOWN-RIGHT": "↘️",
                }
                direction_badge.markdown(
                    f"<div class='gaze-direction'>"
                    f"{dir_emoji_map.get(gaze.direction,'👁️')} {gaze.direction}"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                gaze_x_display.metric("Gaze X", f"{gaze.gaze_x:+.3f}")
                gaze_y_display.metric("Gaze Y", f"{gaze.gaze_y:+.3f}")
                blink_badge.markdown(
                    f"<div class='gl-card' style='padding:0.5rem; text-align:center'>"
                    f"{'👁️ Eyes open' if not (gaze.blink_left or gaze.blink_right) else '😑 Blink!'}"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                _render_gaze_map(gaze_map, gaze.gaze_x, gaze.gaze_y)
            time.sleep(0.05)


def _run_opencv_tracker(direction_badge, gaze_x_display, gaze_y_display,
                        blink_badge, fps_display, gaze_map):
    """
    Fallback: captures frames via OpenCV and displays them with st.image.
    Less smooth than WebRTC but works anywhere.
    """
    st.info("ℹ️ streamlit-webrtc not installed. Using OpenCV fallback "
            "(may not work in all browsers). Run `pip install streamlit-webrtc` "
            "for the best experience.")

    run = st.checkbox("▶️ Start Camera", key="cv_run")
    frame_placeholder = st.empty()

    if not run:
        frame_placeholder.markdown(
            "<div style='background:#1E2130; border-radius:12px; height:360px; "
            "display:flex; align-items:center; justify-content:center; color:#444; "
            "font-size:1.2rem; border:2px dashed #2A2D45'>"
            "📷 Camera paused — check the box above to start"
            "</div>",
            unsafe_allow_html=True,
        )
        return

    tracker = GazeTracker(smooth_factor=0.35)
    cap     = cv2.VideoCapture(0)

    if not cap.isOpened():
        st.error("❌ Could not open webcam. Please check camera permissions.")
        return

    prev_t = time.time()
    try:
        while run:
            ret, frame = cap.read()
            if not ret:
                st.warning("⚠️ Could not read from camera.")
                break

            frame = cv2.flip(frame, 1)   # Mirror so left/right feels natural
            annotated, gaze = tracker.process_frame(frame)

            # Convert BGR → RGB for Streamlit
            frame_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)

            # Update stats
            now  = time.time()
            fps  = 1.0 / max(now - prev_t, 1e-9)
            prev_t = now
            fps_display.metric("FPS", f"{fps:.0f}")

            if gaze:
                st.session_state.last_gaze_dir = gaze.direction

                # Feed gaze into cursor controller (if active)
                ctrl = st.session_state.get("cursor_ctrl")
                if ctrl and st.session_state.get("cursor_enabled"):
                    ctrl.update_gaze(gaze)

                dir_emoji_map = {
                    "CENTER": "🎯", "LEFT": "⬅️", "RIGHT": "➡️",
                    "UP": "⬆️", "DOWN": "⬇️",
                    "UP-LEFT": "↖️", "UP-RIGHT": "↗️",
                    "DOWN-LEFT": "↙️", "DOWN-RIGHT": "↘️",
                }
                direction_badge.markdown(
                    f"<div class='gaze-direction'>"
                    f"{dir_emoji_map.get(gaze.direction, '👁️')} {gaze.direction}"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                gaze_x_display.metric("Gaze X", f"{gaze.gaze_x:+.3f}")
                gaze_y_display.metric("Gaze Y", f"{gaze.gaze_y:+.3f}")
                is_blinking = gaze.blink_left and gaze.blink_right
                blink_badge.markdown(
                    f"<div class='gl-card' style='padding:0.5rem; text-align:center; "
                    f"border-color:{'#FF4757' if is_blinking else '#2A2D45'}'>"
                    f"{'😑 BLINK — clicking!' if is_blinking else '👁️ Eyes open'}"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                _render_gaze_map(gaze_map, gaze.gaze_x, gaze.gaze_y)

            # Re-read checkbox state
            run = st.session_state.get("cv_run", False)

    finally:
        cap.release()
        tracker.release()


def _render_gaze_map(placeholder, gx: float, gy: float):
    """Draw a small canvas showing where on screen the user is looking."""
    W, H = 180, 140
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    canvas[:] = (30, 35, 52)  # Dark background

    # Grid lines (3×3 zones)
    for x in [W // 3, 2 * W // 3]:
        cv2.line(canvas, (x, 0), (x, H), (60, 65, 90), 1)
    for y in [H // 3, 2 * H // 3]:
        cv2.line(canvas, (0, y), (W, y), (60, 65, 90), 1)

    # Gaze dot: map -1..+1 → 0..W/H
    dot_x = int((gx + 1) / 2 * W)
    dot_y = int((gy + 1) / 2 * H)
    dot_x = max(6, min(W - 6, dot_x))
    dot_y = max(6, min(H - 6, dot_y))

    # Pulsing circle
    cv2.circle(canvas, (dot_x, dot_y), 14, (0, 120, 80), -1)
    cv2.circle(canvas, (dot_x, dot_y), 7,  (0, 201, 167), -1)
    cv2.circle(canvas, (dot_x, dot_y), 3,  (255, 255, 255), -1)

    canvas_rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    placeholder.image(canvas_rgb, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3: COMMUNICATION BOARD
# ══════════════════════════════════════════════════════════════════════════════

def page_communicate():
    st.markdown("<div class='section-header'>💬 Communication Board</div>",
                unsafe_allow_html=True)

    # ── Speech output box ──────────────────────────────────────────────────────
    render_speech_box()
    st.markdown("---")

    # ── Edit box (lets user tweak the queued text) ─────────────────────────────
    edited = st.text_area("✏️ Edit before speaking", value=st.session_state.speech_text,
                          height=70, key="edit_speech_area")
    if edited != st.session_state.speech_text:
        st.session_state.speech_text = edited

    st.markdown("---")

    # ── Category tabs ──────────────────────────────────────────────────────────
    category_names = list(SYMBOL_CATEGORIES.keys())
    tabs = st.tabs(category_names)

    for tab, cat_name in zip(tabs, category_names):
        with tab:
            symbols = SYMBOL_CATEGORIES[cat_name]
            # 4 columns of symbols
            cols = st.columns(4)
            for idx, sym in enumerate(symbols):
                with cols[idx % 4]:
                    _render_symbol_button(sym)

    st.markdown("---")

    # ── All quick phrases ──────────────────────────────────────────────────────
    st.markdown("<div class='section-header'>⚡ All Quick Phrases</div>",
                unsafe_allow_html=True)
    q_cols = st.columns(2)
    for i, phrase in enumerate(QUICK_PHRASES):
        with q_cols[i % 2]:
            if st.button(f"💬 {phrase}", key=f"allqp_{i}", use_container_width=True):
                st.session_state.speech_text = phrase
                speak(phrase, st.session_state.lang)
                st.session_state.history.append(
                    {"text": phrase, "time": time.strftime("%H:%M")}
                )
                st.rerun()

    st.markdown("---")

    # ── History ────────────────────────────────────────────────────────────────
    if st.session_state.history:
        with st.expander("📜 Spoken History", expanded=False):
            for item in reversed(st.session_state.history[-20:]):
                st.markdown(
                    f"<div style='color:#AAB2C4; font-size:0.85rem; "
                    f"padding:0.3rem 0; border-bottom:1px solid #2A2D45'>"
                    f"<code style='color:#555'>{item['time']}</code>  {item['text']}"
                    f"</div>",
                    unsafe_allow_html=True,
                )


def _render_symbol_button(sym: dict):
    """Render a single symbol as a big clickable button."""
    label  = sym["label"]
    phrase = sym["phrase"]
    emoji  = sym["symbol"]

    # Track usage count
    count = st.session_state.usage_counts.get(label, 0)
    badge = f" <small style='color:#00C9A7'>×{count}</small>" if count > 0 else ""

    if st.button(
        f"{emoji}\n{label}",
        key=f"sym_{label}",
        use_container_width=True,
        help=phrase,
    ):
        st.session_state.speech_text = phrase
        st.session_state.usage_counts[label] = count + 1
        speak(phrase, st.session_state.lang)
        st.session_state.history.append(
            {"text": phrase, "time": time.strftime("%H:%M")}
        )
        st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4: ON-SCREEN KEYBOARD
# ══════════════════════════════════════════════════════════════════════════════

def page_keyboard():
    st.markdown("<div class='section-header'>⌨️ On-Screen Keyboard</div>",
                unsafe_allow_html=True)

    st.markdown("""
    <div class='tip-box'>
        💡 Click each letter to build a word. Use <strong>SPACE</strong>,
        <strong>DELETE</strong>, and <strong>SPEAK</strong> below.
    </div>
    """, unsafe_allow_html=True)

    # ── Typed text display ─────────────────────────────────────────────────────
    st.markdown(
        f"<div class='speech-output' style='font-size:1.4rem; letter-spacing:0.05em'>"
        f"{st.session_state.typed_text or '<em style=\"color:#333\">Start typing…</em>'}"
        f"</div>",
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)

    # ── Alphabet rows ──────────────────────────────────────────────────────────
    ROWS = ["QWERTYUIOP", "ASDFGHJKL", "ZXCVBNM"]
    for row in ROWS:
        cols = st.columns(len(row))
        for col, letter in zip(cols, row):
            with col:
                if st.button(letter, key=f"key_{letter}", use_container_width=True):
                    st.session_state.typed_text += letter
                    st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Number row ─────────────────────────────────────────────────────────────
    num_cols = st.columns(10)
    for col, digit in zip(num_cols, NUMBERS):
        with col:
            if st.button(digit, key=f"key_d{digit}", use_container_width=True):
                st.session_state.typed_text += digit
                st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Special keys ───────────────────────────────────────────────────────────
    s_cols = st.columns(5)
    with s_cols[0]:
        if st.button("⎵  SPACE", key="key_space", use_container_width=True):
            st.session_state.typed_text += " "
            st.rerun()
    with s_cols[1]:
        if st.button("⌫ DELETE", key="key_del", use_container_width=True):
            st.session_state.typed_text = st.session_state.typed_text[:-1]
            st.rerun()
    with s_cols[2]:
        if st.button("🗑️ CLEAR", key="key_clr", use_container_width=True):
            st.session_state.typed_text = ""
            st.rerun()
    with s_cols[3]:
        if st.button("→ TO BOARD", key="key_tospeech", use_container_width=True):
            st.session_state.speech_text = st.session_state.typed_text
            st.rerun()
    with s_cols[4]:
        if st.button("🔊 SPEAK", key="key_speak", use_container_width=True,
                     disabled=not bool(st.session_state.typed_text)):
            text = st.session_state.typed_text
            speak(text, st.session_state.lang)
            st.session_state.history.append(
                {"text": text, "time": time.strftime("%H:%M")}
            )

    # ── Common word shortcuts ──────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("<div class='section-header' style='font-size:1rem'>💡 Word Shortcuts</div>",
                unsafe_allow_html=True)
    common_words = ["I", "am", "the", "is", "can", "you", "please",
                    "need", "want", "help", "yes", "no", "good", "okay"]
    w_cols = st.columns(7)
    for i, word in enumerate(common_words):
        with w_cols[i % 7]:
            if st.button(word, key=f"word_{word}", use_container_width=True):
                # Append word with a space
                t = st.session_state.typed_text
                if t and not t.endswith(" "):
                    t += " "
                st.session_state.typed_text = t + word
                st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5: SETTINGS
# ══════════════════════════════════════════════════════════════════════════════

def page_settings():
    st.markdown("<div class='section-header'>⚙️ Settings</div>",
                unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    # ── Voice & Language ───────────────────────────────────────────────────────
    with col1:
        st.markdown("<div class='gl-card'>", unsafe_allow_html=True)
        st.markdown("**🔊 Voice & Language**")
        lang_name = st.selectbox(
            "Language",
            options=list(LANGUAGES.keys()),
            index=list(LANGUAGES.values()).index(st.session_state.lang),
        )
        st.session_state.lang = LANGUAGES[lang_name]

        speech_rate = st.selectbox("Speech Speed", ["Normal", "Slow"])
        slow_mode = speech_rate == "Slow"

        test_text = st.text_input("Test phrase", value="Hello, I am using Gazelink.")
        if st.button("🔊 Test TTS", use_container_width=True):
            speak(test_text, st.session_state.lang, slow=slow_mode)

        st.markdown("</div>", unsafe_allow_html=True)

    # ── Eye Tracking ───────────────────────────────────────────────────────────
    with col2:
        st.markdown("<div class='gl-card'>", unsafe_allow_html=True)
        st.markdown("**👁️ Eye Tracking**")

        dwell = st.slider(
            "Dwell Time (seconds)",
            min_value=0.5, max_value=3.0, step=0.1,
            value=st.session_state.dwell_time,
            help="How long to look at a button before it auto-selects.",
        )
        st.session_state.dwell_time = dwell

        smooth = st.slider(
            "Gaze Smoothing",
            min_value=0.0, max_value=0.9, step=0.05,
            value=0.35,
            help="Higher = smoother but more lag. 0.35 is recommended.",
        )

        camera_idx = st.number_input("Camera Index", min_value=0, max_value=4,
                                     value=0,
                                     help="0 = built-in webcam, 1 = first USB camera, etc.")

        st.markdown("</div>", unsafe_allow_html=True)

    # ── Session statistics ─────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("<div class='section-header'>📊 Session Statistics</div>",
                unsafe_allow_html=True)

    elapsed = int(time.time() - st.session_state.session_start)
    mins, secs = divmod(elapsed, 60)

    stat_cols = st.columns(4)
    stats = [
        ("⏱️ Session time",   f"{mins:02d}:{secs:02d}"),
        ("💬 Phrases spoken", str(len(st.session_state.history))),
        ("🔤 Typed chars",    str(len(st.session_state.typed_text))),
        ("🌐 Language",       lang_name),
    ]
    for col, (label, value) in zip(stat_cols, stats):
        with col:
            st.metric(label, value)

    # ── Most used symbols ──────────────────────────────────────────────────────
    if st.session_state.usage_counts:
        st.markdown("---")
        st.markdown("**🏆 Most Used Symbols**")
        sorted_usage = sorted(
            st.session_state.usage_counts.items(), key=lambda x: x[1], reverse=True
        )
        for label, count in sorted_usage[:10]:
            st.markdown(
                f"<div style='display:flex; justify-content:space-between; "
                f"padding:0.25rem 0.5rem; border-bottom:1px solid #2A2D45'>"
                f"<span style='color:#E8ECF0'>{label}</span>"
                f"<span style='color:#00C9A7; font-weight:700'>{count}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

    # ── Reset ──────────────────────────────────────────────────────────────────
    st.markdown("---")
    if st.button("🔄 Reset Session", use_container_width=False):
        for key in ["speech_text", "typed_text", "history", "usage_counts"]:
            st.session_state[key] = [] if key in ("history", "usage_counts") else ""
        if isinstance(st.session_state.usage_counts, list):
            st.session_state.usage_counts = {}
        st.session_state.session_start = time.time()
        st.success("✅ Session reset!")
        st.rerun()

    # ── About ──────────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("""
    <div class='gl-card'>
    <strong style='color:#00C9A7'>About Gazelink</strong><br><br>
    Gazelink is an open-source, low-cost AAC system built for individuals with
    speech and motor disabilities. It replaces expensive IR eye-trackers with a
    standard webcam + MediaPipe AI.<br><br>
    <strong>Tech Stack:</strong> Python · Streamlit · MediaPipe · OpenCV · gTTS<br>
    <strong>Use cases:</strong> ALS · Paralysis · Autism · Stroke recovery<br><br>
    <em style='color:#555'>Built with ❤️ for accessibility</em>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# ROUTER — dispatch to the right page
# ══════════════════════════════════════════════════════════════════════════════

def main():
    p = st.session_state.current_page
    if   p == "🏠 Home":          page_home()
    elif p == "👁️ Eye Tracking":  page_eye_tracking()
    elif p == "💬 Communicate":   page_communicate()
    elif p == "⌨️ Keyboard":      page_keyboard()
    elif p == "⚙️ Settings":      page_settings()
    else:
        page_home()


if __name__ == "__main__":
    main()
