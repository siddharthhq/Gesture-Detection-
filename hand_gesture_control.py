"""
Gesture OS v2  —  hand-driven media + canvas control
Changes: mute removed, eraser gesture, 30+ FPS optimisations, cyberpunk UI
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import subprocess
import threading

from mediapipe.tasks.python import vision
from mediapipe.tasks import python

# ──────────────────────────────────────────────────────────────
# MediaPipe setup
# ──────────────────────────────────────────────────────────────
BaseOptions           = python.BaseOptions
HandLandmarker        = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
VisionRunningMode     = vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.55,
    min_hand_presence_confidence=0.55,
    min_tracking_confidence=0.55,
)
landmarker = HandLandmarker.create_from_options(options)

# ──────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────
SMOOTH          = 0.80
VOLUME_SMOOTH   = 0.55
VOLUME_DEADZONE = 2
VOLUME_GAIN     = 0.25
ACTION_COOLDOWN = 1.0
ERASER_RADIUS   = 32       # px radius of eraser brush on full-res canvas
PROC_W, PROC_H  = 480, 270 # MediaPipe runs on this smaller frame (half res)

# ──────────────────────────────────────────────────────────────
# Shared state
# ──────────────────────────────────────────────────────────────
volume_lock           = threading.Lock()
target_volume         = 50
applied_volume        = 50
volume_worker_running = True

volume           = 50
prev_x, prev_y   = None, None
prev_volume_x    = None
volume_remainder = 0.0
draw_pts         = []
mode             = "IDLE"
toast_text       = ""
toast_until      = 0.0
fps              = 0.0
last_frame_time  = time.monotonic()
prev_gesture     = None   # edge-detection: fire only on gesture onset

last_media_time  = 0.0
last_volume_time = 0.0

# Spotify running cache — avoid spawning osascript every frame
_spotify_cache      = False
_spotify_cache_time = -999.0
SPOTIFY_CACHE_TTL   = 4.0

# ──────────────────────────────────────────────────────────────
# System / AppleScript helpers
# ──────────────────────────────────────────────────────────────

def run_apple_script_async(script: str):
    """Fire-and-forget AppleScript — never blocks the video loop."""
    subprocess.Popen(
        ["osascript", "-e", script],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def is_spotify_running() -> bool:
    global _spotify_cache, _spotify_cache_time
    now = time.monotonic()
    if now - _spotify_cache_time < SPOTIFY_CACHE_TTL:
        return _spotify_cache
    try:
        out = subprocess.run(
            ["osascript", "-e",
             'tell application "System Events" to (name of processes) contains "Spotify"'],
            capture_output=True, text=True, timeout=1.0,
        )
        _spotify_cache = out.stdout.strip().lower() == "true"
    except Exception:
        _spotify_cache = False
    _spotify_cache_time = now
    return _spotify_cache


def show_toast(message: str, duration: float = 1.5):
    global toast_text, toast_until
    toast_text  = message
    toast_until = time.monotonic() + duration


# ──────────────────────────────────────────────────────────────
# Volume background thread
# ──────────────────────────────────────────────────────────────

def _set_volume_sync(val: int):
    global last_volume_time
    now = time.monotonic()
    if now - last_volume_time < 0.04:
        return None
    val = max(0, min(100, int(val)))
    subprocess.run(
        ["osascript", "-e", f"set volume output volume {val}"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    last_volume_time = now
    return val


def queue_volume(val: int):
    global target_volume
    with volume_lock:
        target_volume = max(0, min(100, int(val)))


def volume_worker():
    global applied_volume
    while volume_worker_running:
        pending = None
        with volume_lock:
            if target_volume != applied_volume:
                pending = target_volume
        if pending is None:
            time.sleep(0.012)
            continue
        updated = _set_volume_sync(pending)
        if updated is None:
            time.sleep(0.012)
            continue
        with volume_lock:
            applied_volume = updated


# ──────────────────────────────────────────────────────────────
# Media actions
# ──────────────────────────────────────────────────────────────

def toggle_play_pause():
    global last_media_time
    now = time.monotonic()
    if now - last_media_time < ACTION_COOLDOWN:
        return
    if is_spotify_running():
        run_apple_script_async('tell application "Spotify" to playpause')
    else:
        # F8 = media Play/Pause on Apple keyboards
        run_apple_script_async('tell application "System Events" to key code 100')
    last_media_time = now
    show_toast("PLAY / PAUSE")


# ──────────────────────────────────────────────────────────────
# Geometry helpers
# ──────────────────────────────────────────────────────────────

def smooth_val(curr, prev, factor):
    if prev is None:
        return curr
    return int(prev * factor + curr * (1 - factor))


def finger_up(lm, tip, pip):
    return lm[tip].y < lm[pip].y


def finger_down(lm, tip, pip):
    return lm[tip].y > lm[pip].y


# ──────────────────────────────────────────────────────────────
# Gesture classifiers
# ──────────────────────────────────────────────────────────────

def is_pointing(lm):
    """Only index finger up."""
    return (finger_up(lm, 8, 6)
            and finger_down(lm, 12, 10)
            and finger_down(lm, 16, 14)
            and finger_down(lm, 20, 18))


def is_two_finger_raw(lm):
    """Index + middle up, ring + pinky down."""
    return (finger_up(lm, 8, 6)
            and finger_up(lm, 12, 10)
            and finger_down(lm, 16, 14)
            and finger_down(lm, 20, 18))


def is_flat(lm):
    """All four fingers up (open palm)."""
    return (finger_up(lm, 8, 6)
            and finger_up(lm, 12, 10)
            and finger_up(lm, 16, 14)
            and finger_up(lm, 20, 18))


def is_fist(lm):
    return (finger_down(lm, 8, 6)
            and finger_down(lm, 12, 10)
            and finger_down(lm, 16, 14)
            and finger_down(lm, 20, 18))


def detect_gesture(lm) -> str:
    """
    Priority order (most specific → least):
      VOLUME   – 5 fingers (open palm, thumb out)
      CLEAR    – 4 fingers (open palm, thumb tucked)
      DRAW     – only index up
      PLAY/PAUSE – index+middle up, thumb extended outward (peace sign)
      ERASE    – index+middle up, thumb NOT extended (two-finger pinch-ish)
      IDLE     – everything else
    """
    if is_flat(lm):
        thumb_tip  = np.array([lm[4].x,  lm[4].y])
        index_mcp  = np.array([lm[5].x,  lm[5].y])
        thumb_out  = np.linalg.norm(thumb_tip - index_mcp) > 0.14
        return "VOLUME" if thumb_out else "CLEAR"
        
    if is_pointing(lm):
        return "DRAW"
        
    if is_two_finger_raw(lm):
        # Separate peace-sign from eraser by thumb extension
        thumb_tip  = np.array([lm[4].x,  lm[4].y])
        index_mcp  = np.array([lm[5].x,  lm[5].y])
        thumb_out  = np.linalg.norm(thumb_tip - index_mcp) > 0.14
        return "PLAY/PAUSE" if thumb_out else "ERASE"
        
    if is_fist(lm):
        pass # Function kept, but action reassigned
        
    return "IDLE"


# ──────────────────────────────────────────────────────────────
# Cyberpunk colour palette
# ──────────────────────────────────────────────────────────────
C_PANEL    = (12,  16,  28)
C_CYAN     = (0,   255, 220)
C_MAGENTA  = (180, 0,   255)
C_AMBER    = (0,   190, 255)
C_DIM      = (55,  72,  95)
C_TEXT     = (200, 220, 240)
C_TEXT_DIM = (85,  105, 135)
C_GREEN    = (0,   230, 130)
C_RED      = (0,   60,  255)

FONT       = cv2.FONT_HERSHEY_SIMPLEX
FONT_D     = cv2.FONT_HERSHEY_DUPLEX

MODE_COLORS = {
    "DRAW":       C_MAGENTA,
    "ERASE":      (0, 140, 255),
    "VOLUME":     C_CYAN,
    "PLAY/PAUSE": C_GREEN,
    "CLEAR":      C_RED,
    "HOLD":       C_AMBER,
    "IDLE":       C_DIM,
    "NO HAND":    C_DIM,
}

# Pre-built scanline texture (rebuilt if resolution changes)
_scanline_cache  = None
_scanline_shape  = None


def get_scanlines(h, w):
    global _scanline_cache, _scanline_shape
    if _scanline_shape == (h, w):
        return _scanline_cache
    sl = np.zeros((h, w, 3), dtype=np.uint8)
    sl[0::3, :] = (5, 6, 10)
    _scanline_cache = sl
    _scanline_shape = (h, w)
    return sl


# ──────────────────────────────────────────────────────────────
# Drawing utilities
# ──────────────────────────────────────────────────────────────

def corner_bracket(frame, x0, y0, x1, y1, color, size=16, thick=2):
    segs = [
        ((x0, y0 + size), (x0, y0), (x0 + size, y0)),
        ((x1 - size, y0), (x1, y0), (x1, y0 + size)),
        ((x0, y1 - size), (x0, y1), (x0 + size, y1)),
        ((x1 - size, y1), (x1, y1), (x1, y1 - size)),
    ]
    for a, b, c in segs:
        cv2.line(frame, a, b, color, thick, cv2.LINE_AA)
        cv2.line(frame, b, c, color, thick, cv2.LINE_AA)


def glitch_text(frame, text, x, y, font, scale, color, thick):
    """Text with subtle 2-px chromatic aberration."""
    r, g, b = color
    cv2.putText(frame, text, (x + 2, y), font, scale,
                (0, g // 4, b), thick, cv2.LINE_AA)
    cv2.putText(frame, text, (x - 2, y), font, scale,
                (r, g // 4, 0), thick, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), font, scale, color, thick, cv2.LINE_AA)


def segmented_bar(frame, x0, y0, bar_w, bar_h, value, max_val=100,
                  fill_color=C_CYAN, n_segs=8):
    gap   = 2
    seg_w = max(1, (bar_w - gap * (n_segs - 1)) // n_segs)
    filled_segs = int(n_segs * value / max_val)
    cv2.rectangle(frame, (x0, y0), (x0 + bar_w, y0 + bar_h), (18, 24, 38), -1)
    for i in range(n_segs):
        sx = x0 + i * (seg_w + gap)
        if i < filled_segs:
            fade = 1.0 - i * 0.06
            c    = tuple(int(ch * fade) for ch in fill_color)
            cv2.rectangle(frame, (sx, y0), (sx + seg_w, y0 + bar_h), c, -1)
    cv2.rectangle(frame, (x0, y0), (x0 + bar_w, y0 + bar_h), C_DIM, 1)


PANEL_W = 298   # left HUD panel width


def draw_hud(frame, confidence, hold_active):
    h, w = frame.shape[:2]

    # Scanline texture
    sl = get_scanlines(h, w)
    cv2.addWeighted(frame, 0.93, sl, 0.07, 0, frame)

    # Left panel fill
    ov = frame.copy()
    cv2.rectangle(ov, (0, 0), (PANEL_W, h), C_PANEL, -1)
    cv2.addWeighted(ov, 0.68, frame, 0.32, 0, frame)

    # Panel edge + tick marks
    cv2.line(frame, (PANEL_W, 0), (PANEL_W, h), C_CYAN, 1, cv2.LINE_AA)
    for ty in range(0, h, 36):
        cv2.line(frame, (PANEL_W - 5, ty), (PANEL_W, ty), C_CYAN, 1)

    # ── Title
    glitch_text(frame, "GESTURE//OS", 16, 42, FONT_D, 0.88, C_CYAN, 2)
    cv2.putText(frame, "v2.0  |  hand-driven control", (16, 64),
                FONT, 0.36, C_TEXT_DIM, 1, cv2.LINE_AA)
    cv2.line(frame, (14, 72), (PANEL_W - 14, 72), C_DIM, 1)

    # ── Mode badge
    mc     = MODE_COLORS.get(mode, C_DIM)
    by0    = 80
    cv2.rectangle(frame, (12, by0), (PANEL_W - 12, by0 + 32), (14, 20, 34), -1)
    corner_bracket(frame, 12, by0, PANEL_W - 12, by0 + 32, mc, size=9, thick=2)
    cv2.putText(frame, f"MODE: {mode}", (20, by0 + 22),
                FONT, 0.60, mc, 2, cv2.LINE_AA)

    # ── Volume
    cv2.putText(frame, "OUTPUT VOLUME", (14, 136), FONT, 0.36, C_TEXT_DIM, 1, cv2.LINE_AA)
    cv2.putText(frame, f"{volume}%", (PANEL_W - 52, 136),
                FONT, 0.44, C_CYAN, 1, cv2.LINE_AA)
    segmented_bar(frame, 14, 142, PANEL_W - 28, 11, volume, fill_color=C_CYAN)

    # ── Tracking confidence
    cv2.putText(frame, "TRACKING", (14, 174), FONT, 0.36, C_TEXT_DIM, 1, cv2.LINE_AA)
    cv2.putText(frame, f"{int(confidence*100)}%", (PANEL_W - 52, 174),
                FONT, 0.36, C_TEXT_DIM, 1, cv2.LINE_AA)
    conf_color = C_CYAN if confidence > 0.7 else C_AMBER if confidence > 0.4 else C_RED
    segmented_bar(frame, 14, 180, PANEL_W - 28, 8, int(confidence * 100),
                  fill_color=conf_color, n_segs=10)

    cv2.line(frame, (14, 200), (PANEL_W - 14, 200), C_DIM, 1)

    # ── Gesture guide
    guide = [
        ("☞  POINT",       "Draw",          C_MAGENTA),
        ("✌  2-FINGER",    "Erase (drag)",  (0, 140, 255)),
        ("✋  5-FINGER",   "Volume slide",  C_CYAN),
        ("✌  PEACE SIGN",  "Play / Pause",  C_GREEN),
        ("🖐  4-FINGER",    "Clear canvas",  C_RED),
        ("✋✋ BOTH PALMS", "Freeze all",    C_AMBER),
    ]
    gy = 218
    for icon, label, gc in guide:
        cv2.putText(frame, icon,  (14, gy),  FONT, 0.36, gc,        1, cv2.LINE_AA)
        cv2.putText(frame, label, (128, gy), FONT, 0.36, C_TEXT_DIM, 1, cv2.LINE_AA)
        gy += 21

    if hold_active:
        cv2.line(frame, (14, gy + 2), (PANEL_W - 14, gy + 2), C_AMBER, 1)
        cv2.putText(frame, "[ HOLD — PAUSED ]", (14, gy + 18),
                    FONT, 0.40, C_AMBER, 1, cv2.LINE_AA)

    # ── FPS counter (top-right)
    fps_c = C_CYAN if fps >= 25 else C_AMBER if fps >= 15 else C_RED
    cv2.putText(frame, f"{fps:04.1f} FPS", (w - 128, 32),
                FONT, 0.54, fps_c, 2, cv2.LINE_AA)
    corner_bracket(frame, w - 136, 12, w - 8, 44, fps_c, size=8, thick=1)

    # ── Outer frame brackets
    corner_bracket(frame, 0, 0, w - 1, h - 1, C_DIM, size=28, thick=1)

    # ── Toast
    _draw_toast(frame)


def _draw_toast(frame):
    now = time.monotonic()
    if now >= toast_until or not toast_text:
        return
    tx0, ty0 = PANEL_W + 18, 14
    tx1, ty1 = tx0 + 370, ty0 + 44
    ov = frame.copy()
    cv2.rectangle(ov, (tx0, ty0), (tx1, ty1), C_PANEL, -1)
    cv2.addWeighted(ov, 0.78, frame, 0.22, 0, frame)
    mc = MODE_COLORS.get(mode, C_CYAN)
    corner_bracket(frame, tx0, ty0, tx1, ty1, mc, size=9, thick=1)
    cv2.putText(frame, toast_text[:36], (tx0 + 12, ty0 + 28),
                FONT, 0.56, C_TEXT, 2, cv2.LINE_AA)


def choose_primary_hand(hands):
    return max(hands, key=lambda hd: hd["score"])


# ──────────────────────────────────────────────────────────────
# Camera + main loop
# ──────────────────────────────────────────────────────────────

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  960)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
cap.set(cv2.CAP_PROP_FPS,          60)
cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)   # ← don't queue stale frames

canvas      = None
mp_counter  = 0
mp_every    = 1          # adaptive skip: run MediaPipe every N frames
last_result = None       # cache last detection for skipped frames

volume_thread = threading.Thread(target=volume_worker, daemon=True)
volume_thread.start()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    now = time.monotonic()
    dt  = max(now - last_frame_time, 1e-6)
    fps = fps * 0.92 + (1.0 / dt) * 0.08
    last_frame_time = now

    # Adaptive frame-skip: skip MediaPipe on alternate frames when slow
    mp_every    = 2 if fps < 20 else 1
    mp_counter += 1

    frame = cv2.flip(frame, 1)
    h, w  = frame.shape[:2]

    if canvas is None:
        canvas = np.zeros((h, w, 3), dtype=np.uint8)

    # ── MediaPipe on downscaled frame (biggest FPS gain) ───────────────
    if mp_counter % mp_every == 0:
        small  = cv2.resize(frame, (PROC_W, PROC_H), interpolation=cv2.INTER_NEAREST)
        rgb    = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        last_result = landmarker.detect_for_video(mp_img, int(time.time() * 1000))

    result = last_result

    # ── Parse hands ────────────────────────────────────────────────────
    hands = []
    if result and result.hand_landmarks:
        for idx, lm in enumerate(result.hand_landmarks):
            handed = (result.handedness[idx][0]
                      if result.handedness and idx < len(result.handedness) else None)
            score = handed.score         if handed else 0.0
            label = handed.category_name if handed else f"Hand {idx+1}"
            hands.append({"lm": lm, "score": score, "label": label})

    hold_active = (len(hands) >= 2
                   and all(is_flat(h["lm"]) for h in hands[:2]))

    # ── Draw skeletons ──────────────────────────────────────────────────
    palette = [C_CYAN, C_MAGENTA]
    for idx, hand in enumerate(hands):
        lm    = hand["lm"]
        color = palette[idx % 2]
        pts   = [(int(lm[i].x * w), int(lm[i].y * h)) for i in range(21)]
        conns = [
            (0,1),(1,2),(2,3),(3,4),
            (0,5),(5,6),(6,7),(7,8),
            (5,9),(9,10),(10,11),(11,12),
            (9,13),(13,14),(14,15),(15,16),
            (13,17),(17,18),(18,19),(19,20),
        ]
        for s, e in conns:
            cv2.line(frame, pts[s], pts[e], color, 1, cv2.LINE_AA)
        for i, p in enumerate(pts):
            r = 4 if i in (4, 8, 12, 16, 20) else 2
            cv2.circle(frame, p, r, color, -1, cv2.LINE_AA)
        wx, wy = pts[0]
        cv2.putText(frame, f"{hand['label']} {int(hand['score']*100)}%",
                    (wx - 20, wy - 18), FONT, 0.37, color, 1, cv2.LINE_AA)

    primary    = choose_primary_hand(hands) if hands else None
    confidence = primary["score"] if primary else 0.0

    # ── Gesture dispatch ────────────────────────────────────────────────
    if hold_active:
        mode             = "HOLD"
        prev_gesture     = None
        prev_volume_x    = None
        volume_remainder = 0.0
        draw_pts.clear()

    elif primary:
        lm = primary["lm"]

        # Index-fingertip in full-res px (smoothed)
        raw_x = int(lm[8].x * w)
        raw_y = int(lm[8].y * h)
        sx    = smooth_val(raw_x, prev_x, SMOOTH)
        sy    = smooth_val(raw_y, prev_y, SMOOTH)
        prev_x, prev_y = sx, sy

        current_gesture   = detect_gesture(lm)
        gesture_triggered = (current_gesture != prev_gesture)
        prev_gesture      = current_gesture
        mode              = current_gesture

        # ── DRAW ──────────────────────────────────────────────────────
        if current_gesture == "DRAW":
            # Break stroke if we just entered DRAW mode
            if gesture_triggered:
                draw_pts.clear()
            draw_pts.append((sx, sy))
            if len(draw_pts) > 1:
                cv2.line(canvas, draw_pts[-2], draw_pts[-1],
                         (255, 0, 220), 4, cv2.LINE_AA)
            # Cursor ring
            cv2.circle(frame, (sx, sy), 9,  C_MAGENTA, -1,  cv2.LINE_AA)
            cv2.circle(frame, (sx, sy), 11, (255, 255, 255), 1, cv2.LINE_AA)
            prev_volume_x    = None
            volume_remainder = 0.0

        # ── ERASE ─────────────────────────────────────────────────────
        elif current_gesture == "ERASE":
            # Centre between index and middle fingertips
            mid_x = int((lm[8].x + lm[12].x) / 2 * w)
            mid_y = int((lm[8].y + lm[12].y) / 2 * h)
            cv2.circle(canvas, (mid_x, mid_y), ERASER_RADIUS, (0, 0, 0), -1)
            # Eraser cursor
            cv2.circle(frame, (mid_x, mid_y), ERASER_RADIUS, (0, 140, 255), 2, cv2.LINE_AA)
            cv2.circle(frame, (mid_x, mid_y), 5,              (0, 140, 255), -1, cv2.LINE_AA)
            draw_pts.clear()
            prev_volume_x    = None
            volume_remainder = 0.0

        # ── VOLUME ────────────────────────────────────────────────────
        elif current_gesture == "VOLUME":
            vx = smooth_val(sx, prev_volume_x, VOLUME_SMOOTH)
            if prev_volume_x is not None:
                delta = vx - prev_volume_x
                if abs(delta) >= VOLUME_DEADZONE:
                    volume_remainder += delta * VOLUME_GAIN
                    step = int(volume_remainder)
                    if step != 0:
                        volume = max(0, min(100, volume + step))
                        queue_volume(volume)
                        volume_remainder -= step
                        show_toast(f"VOLUME  {volume}%")
            prev_volume_x = vx
            draw_pts.clear()

        # ── PLAY/PAUSE ────────────────────────────────────────────────
        elif current_gesture == "PLAY/PAUSE":
            if gesture_triggered:
                toggle_play_pause()
            draw_pts.clear()
            prev_volume_x    = None
            volume_remainder = 0.0

        # ── CLEAR ─────────────────────────────────────────────────────
        elif current_gesture == "CLEAR":
            if gesture_triggered:
                canvas[:]      = 0
                draw_pts.clear()
                prev_x, prev_y = None, None
                prev_volume_x  = None
                volume_remainder = 0.0
                show_toast("CANVAS  CLEARED")
                cv2.rectangle(frame, (0, 0), (w - 1, h - 1), C_RED, 3)

        # ── IDLE ──────────────────────────────────────────────────────
        else:
            draw_pts.clear()
            prev_volume_x    = None
            volume_remainder = 0.0

    else:
        mode             = "NO HAND"
        prev_gesture     = None
        prev_x, prev_y   = None, None
        prev_volume_x    = None
        volume_remainder = 0.0
        draw_pts.clear()

    # ── Composite canvas paint onto frame ──────────────────────────────
    # Only blend painted pixels — avoids a full-frame weighted add
    mask = canvas.any(axis=2)
    if mask.any():
        blend = cv2.addWeighted(frame, 0.25, canvas, 0.75, 0)
        frame[mask] = blend[mask]

    # ── HUD + display ──────────────────────────────────────────────────
    draw_hud(frame, confidence, hold_active)

    cv2.imshow("Gesture OS", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
volume_worker_running = False
volume_thread.join(timeout=0.3)