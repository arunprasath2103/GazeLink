"""
cursor_control.py
─────────────────
Moves the OS mouse cursor according to gaze position and
triggers a left-click when a blink is detected.

Runs in a background thread — call start() / stop() from app.py.

NEW FEATURES:
  • Velocity mode  — gaze direction drives cursor *speed*, not position.
                     Looking RIGHT accelerates cursor right; centering gaze
                     stops it.  This lets you easily reach screen edges.
  • Hotkey toggle  — press Ctrl+G (configurable) to enable/disable cursor
                     control without touching the UI.

Dependencies:  pip install pyautogui pynput
"""

import time
import threading
import pyautogui
from dataclasses import dataclass
from typing import Optional, Callable

# Safety: pyautogui will NOT raise exception if cursor hits screen edge
pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0.0


# ─── Configuration ────────────────────────────────────────────────────────────

@dataclass
class CursorConfig:
    # ── Movement mode ──────────────────────────────────────────────────────────
    # "velocity"  — gaze direction = cursor speed  (DEFAULT — reaches edges)
    # "position"  — gaze position  = cursor position (old behaviour)
    movement_mode: str = "velocity"

    # Velocity mode: max pixels/second the cursor can travel
    max_speed_px: float = 1200.0

    # Velocity mode: dead-zone — gaze must exceed this magnitude to start moving
    velocity_dead_zone: float = 0.10

    # Velocity mode: speed curve exponent (1=linear, 2=quadratic for finer control)
    speed_exponent: float = 1.6

    # Position mode settings (kept for compatibility / fallback)
    scale_x:   float = 0.85
    scale_y:   float = 0.85
    smooth:    float = 0.50
    dead_zone: float = 0.04

    # Blink click settings
    blink_click_enabled: bool  = True
    blink_min_duration:  float = 0.08   # seconds — shorter blinks are noise
    blink_max_duration:  float = 0.60   # seconds — longer = held shut, not a click
    blink_cooldown:      float = 1.20   # seconds between clicks (prevent double-fire)

    # Polling rate (higher = smoother velocity movement)
    poll_hz: float = 60.0

    # Hotkey to toggle cursor on/off while it's running.
    # A frozenset of key name strings.  Supported modifiers: "ctrl", "shift", "alt".
    # Examples:
    #   frozenset({"ctrl", "g"})      → Ctrl + G   (default)
    #   frozenset({"ctrl", "shift", "e"}) → Ctrl + Shift + E
    #   None                          → hotkey disabled
    hotkey: Optional[frozenset] = frozenset({"ctrl", "m"})


# ─── Controller ───────────────────────────────────────────────────────────────

class CursorController:
    """
    Background thread that:
      • Reads the latest GazeData from a shared slot.

      VELOCITY MODE (default):
        gaze_x/gaze_y control cursor *speed and direction*, not position.
        Cursor keeps moving in the gaze direction until gaze returns to centre.
        Dead-zone stops accidental drift when looking straight ahead.

      POSITION MODE (legacy):
        gaze_x/gaze_y map directly to a screen coordinate.

      • Fires a left-click when a clean blink is detected.
      • Listens for a configurable hotkey to toggle cursor movement on/off.

    Usage:
        ctrl = CursorController()
        ctrl.start()
        # in your webcam loop:
        ctrl.update_gaze(gaze_data_object)
        # when done:
        ctrl.stop()
    """

    def __init__(self, config: Optional[CursorConfig] = None,
                 on_toggle: Optional[Callable[[bool], None]] = None):
        self.cfg   = config or CursorConfig()
        self._gaze = None
        self._lock = threading.Lock()

        self._running = False
        self._active  = True    # Can be flipped by hotkey while thread is running
        self._thread  = None

        # Smoothed / integrated cursor position in screen pixels
        self._cur_x: float = 0.0
        self._cur_y: float = 0.0
        self._initialized = False

        # Blink state machine
        self._blink_start:  Optional[float] = None
        self._last_click_t: float = 0.0
        self._was_blinking: bool  = False

        # Stats (readable from UI)
        self.clicks_fired: int = 0
        self.frames_moved: int = 0

        # Optional callback fired when hotkey changes active state
        self._on_toggle: Optional[Callable[[bool], None]] = on_toggle

        # Hotkey listener internals
        self._hotkey_listener = None
        self._pressed_keys: set = set()

    # ── Public API ─────────────────────────────────────────────────────────────

    def update_gaze(self, gaze) -> None:
        """Feed the latest GazeData object. Call this every webcam frame."""
        with self._lock:
            self._gaze = gaze

    def start(self) -> None:
        """Start the background cursor-control thread and hotkey listener."""
        if self._running:
            return
        self._running = True
        self._thread  = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        self._start_hotkey_listener()

    def stop(self) -> None:
        """Stop the background thread and hotkey listener gracefully."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        self._stop_hotkey_listener()

    def toggle_active(self) -> bool:
        """Toggle cursor movement on/off. Returns the new active state."""
        self._active = not self._active
        if self._on_toggle:
            self._on_toggle(self._active)
        return self._active

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def is_active(self) -> bool:
        """True when cursor movement is currently enabled."""
        return self._active

    # ── Hotkey listener ────────────────────────────────────────────────────────

    def _start_hotkey_listener(self) -> None:
        if not self.cfg.hotkey:
            return
        try:
            from pynput import keyboard as kb

            # Map short modifier names → pynput Key variants
            _MOD_MAP = {
                "ctrl":  {kb.Key.ctrl, kb.Key.ctrl_l, kb.Key.ctrl_r},
                "shift": {kb.Key.shift, kb.Key.shift_l, kb.Key.shift_r},
                "alt":   {kb.Key.alt, kb.Key.alt_l, kb.Key.alt_r},
            }

            def _name(key):
                """Return a canonical lowercase string name for any key."""
                try:
                    ch = key.char
                    if ch:
                        return ch.lower()
                except AttributeError:
                    pass
                for short, variants in _MOD_MAP.items():
                    if key in variants:
                        return short
                return key.name if hasattr(key, "name") else str(key)

            def on_press(key):
                self._pressed_keys.add(_name(key))
                if self.cfg.hotkey and self.cfg.hotkey.issubset(self._pressed_keys):
                    self.toggle_active()

            def on_release(key):
                self._pressed_keys.discard(_name(key))

            self._hotkey_listener = kb.Listener(
                on_press=on_press, on_release=on_release, daemon=True
            )
            self._hotkey_listener.start()

        except ImportError:
            pass   # pynput not installed — hotkey silently disabled
        except Exception:
            pass

    def _stop_hotkey_listener(self) -> None:
        if self._hotkey_listener:
            try:
                self._hotkey_listener.stop()
            except Exception:
                pass
            self._hotkey_listener = None

    # ── Internal loop ──────────────────────────────────────────────────────────

    def _loop(self) -> None:
        interval = 1.0 / self.cfg.poll_hz
        screen_w, screen_h = pyautogui.size()

        # Seed smoothed position from current cursor location
        cx, cy = pyautogui.position()
        self._cur_x = float(cx)
        self._cur_y = float(cy)
        self._initialized = True

        while self._running:
            t_start = time.perf_counter()

            with self._lock:
                gaze = self._gaze

            if gaze is not None and self._active:
                if self.cfg.movement_mode == "velocity":
                    self._move_velocity(gaze, screen_w, screen_h, interval)
                else:
                    self._move_position(gaze, screen_w, screen_h)
                self._check_blink(gaze)

            elapsed = time.perf_counter() - t_start
            sleep_t = interval - elapsed
            if sleep_t > 0:
                time.sleep(sleep_t)

    # ── Velocity-based movement ────────────────────────────────────────────────

    def _move_velocity(self, gaze, sw: int, sh: int, dt: float) -> None:
        """
        Map gaze_x/gaze_y → cursor velocity (pixels/second).

        • |gaze| <= velocity_dead_zone  →  zero velocity (cursor stops)
        • |gaze| >  velocity_dead_zone  →  velocity scales with
          (gaze − dead_zone)^speed_exponent × max_speed_px

        Effect: looking right keeps cursor moving right until eyes return to
        centre — so the cursor can easily reach any screen edge.
        """
        def axis_vel(v: float) -> float:
            sign = 1.0 if v >= 0 else -1.0
            mag  = abs(v)
            dz   = self.cfg.velocity_dead_zone
            if mag <= dz:
                return 0.0
            norm  = (mag - dz) / max(1.0 - dz, 1e-6)
            norm  = max(0.0, min(1.0, norm))
            speed = (norm ** self.cfg.speed_exponent) * self.cfg.max_speed_px
            return sign * speed

        vx = axis_vel(gaze.gaze_x)
        vy = axis_vel(gaze.gaze_y)

        self._cur_x = max(0.0, min(float(sw - 1), self._cur_x + vx * dt))
        self._cur_y = max(0.0, min(float(sh - 1), self._cur_y + vy * dt))

        pyautogui.moveTo(int(self._cur_x), int(self._cur_y))
        self.frames_moved += 1

    # ── Position-based movement (original) ────────────────────────────────────

    def _move_position(self, gaze, sw: int, sh: int) -> None:
        gx = gaze.gaze_x
        gy = gaze.gaze_y

        if abs(gx) < self.cfg.dead_zone:
            gx = 0.0
        if abs(gy) < self.cfg.dead_zone:
            gy = 0.0

        target_x = sw / 2 + gx * (sw / 2) * self.cfg.scale_x
        target_y = sh / 2 + gy * (sh / 2) * self.cfg.scale_y
        target_x = max(0.0, min(float(sw - 1), target_x))
        target_y = max(0.0, min(float(sh - 1), target_y))

        s = self.cfg.smooth
        self._cur_x = s * self._cur_x + (1 - s) * target_x
        self._cur_y = s * self._cur_y + (1 - s) * target_y

        pyautogui.moveTo(int(self._cur_x), int(self._cur_y))
        self.frames_moved += 1

    # ── Blink click ────────────────────────────────────────────────────────────

    def _check_blink(self, gaze) -> None:
        if not self.cfg.blink_click_enabled:
            return

        blinking_now = gaze.blink_left and gaze.blink_right
        now = time.perf_counter()

        if blinking_now and not self._was_blinking:
            self._blink_start = now
        elif not blinking_now and self._was_blinking:
            if self._blink_start is not None:
                duration   = now - self._blink_start
                since_last = now - self._last_click_t
                if (self.cfg.blink_min_duration <= duration <= self.cfg.blink_max_duration
                        and since_last >= self.cfg.blink_cooldown):
                    pyautogui.click()
                    self._last_click_t = now
                    self.clicks_fired += 1
            self._blink_start = None

        self._was_blinking = blinking_now
