"""
capture_module.py
Handles capturing face samples for a newly registered student.
Designed to be driven frame-by-frame by the GUI's video loop.

Visual layer: cyberpunk HUD overlay (glowing corner brackets, sweeping
scanline, neon status readouts). Detection/saving logic is unchanged.
"""

import time
import numpy as np
import cv2
import os
from face_utils import get_face_detector, detect_faces

# ---------------------------------------------------------------------------
# Cyberpunk HUD palette (BGR, since that's what OpenCV expects)
# ---------------------------------------------------------------------------
NEON_CYAN = (255, 255, 0)
NEON_CYAN_DIM = (140, 140, 0)
NEON_MAGENTA = (255, 0, 230)
NEON_RED = (60, 60, 255)
NEON_AMBER = (0, 190, 255)
HUD_INK = (18, 14, 10)          # near-black panel fill
FONT = cv2.FONT_HERSHEY_SIMPLEX
MONO_FONT = cv2.FONT_HERSHEY_DUPLEX


def _glow_layer(base_shape):
    """Fresh transparent-black canvas to draw glow sources onto."""
    return np.zeros(base_shape, dtype=np.uint8)


def _blend_glow(frame, glow, blur_ksize=15, intensity=0.85):
    """Blur a layer containing bright shapes and additively blend it onto frame."""
    blurred = cv2.GaussianBlur(glow, (blur_ksize, blur_ksize), 0)
    return cv2.addWeighted(frame, 1.0, blurred, intensity, 0)


def _draw_corner_brackets(canvas, x, y, w, h, color, length_ratio=0.22, thickness=3):
    """Draw four L-shaped targeting brackets instead of a plain rectangle."""
    length = int(min(w, h) * length_ratio)
    length = max(length, 12)

    corners = [
        ((x, y), 1, 1),                  # top-left
        ((x + w, y), -1, 1),             # top-right
        ((x, y + h), 1, -1),             # bottom-left
        ((x + w, y + h), -1, -1),        # bottom-right
    ]
    for (px, py), dx, dy in corners:
        cv2.line(canvas, (px, py), (px + dx * length, py), color, thickness, cv2.LINE_AA)
        cv2.line(canvas, (px, py), (px, py + dy * length), color, thickness, cv2.LINE_AA)


def _draw_reticle(canvas, x, y, w, h, color, tick=0):
    """Small pulsing crosshair ticks at the midpoints of each edge."""
    cx, cy = x + w // 2, y + h // 2
    pulse = 4 + int(2 * abs(np.sin(tick / 8.0)))
    mids = [(cx, y), (cx, y + h), (x, cy), (x + w, cy)]
    for mx, my in mids:
        cv2.circle(canvas, (mx, my), pulse, color, -1, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), 2, color, -1, cv2.LINE_AA)


def _draw_scanline(canvas, x, y, w, h, color, tick):
    """A horizontal scan beam sweeping up and down inside the bounding box,
    with a soft fading trail behind it."""
    period = 40.0
    phase = (tick % period) / period  # 0..1
    sweep = 1 - abs(2 * phase - 1)    # triangle wave 0->1->0
    scan_y = int(y + sweep * h)

    trail = 8
    for i in range(trail):
        ty = scan_y - i * 3 if sweep >= 0.5 else scan_y + i * 3
        if y <= ty <= y + h:
            fade = max(0.0, 1.0 - i / trail)
            c = tuple(int(ch * fade) for ch in color)
            cv2.line(canvas, (x + 4, ty), (x + w - 4, ty), c, 1, cv2.LINE_AA)

    cv2.line(canvas, (x + 4, scan_y), (x + w - 4, scan_y), color, 2, cv2.LINE_AA)


def _hud_panel(frame, x, y, w, h, alpha=0.55):
    """Semi-transparent dark panel so neon text stays legible over any background."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), HUD_INK, -1)
    return cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)


def _neon_text(frame, glow_canvas, text, org, color, scale=0.6, thickness=1):
    """Adds text to both the sharp frame and the glow source layer,
    producing a soft bloom around crisp lettering."""
    cv2.putText(glow_canvas, text, org, MONO_FONT, scale, color, thickness + 3, cv2.LINE_AA)
    cv2.putText(frame, text, org, MONO_FONT, scale, color, thickness, cv2.LINE_AA)


class FaceCapture:
    def __init__(self, student_id, target_samples=60):
        self.student_id = student_id
        self.target_samples = target_samples
        self.count = 0
        self.detector = get_face_detector()
        self.save_dir = os.path.join("dataset", str(student_id))
        os.makedirs(self.save_dir, exist_ok=True)
        self._tick = 0
        self._boot_start = time.time()

    def process_frame(self, frame):
        """
        Takes a BGR frame, detects a face, saves a grayscale crop if a good
        single-face frame is found. Returns (annotated_frame, is_done).
        """
        self._tick += 1

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detect_faces(gray, self.detector)

        annotated = frame.copy()
        glow = _glow_layer(annotated.shape)

        # Faint grid lines across the whole feed for atmosphere
        fh, fw = annotated.shape[:2]
        grid_color = (60, 45, 20)
        for gx in range(0, fw, 40):
            cv2.line(annotated, (gx, 0), (gx, fh), grid_color, 1, cv2.LINE_AA)
        for gy in range(0, fh, 40):
            cv2.line(annotated, (0, gy), (fw, gy), grid_color, 1, cv2.LINE_AA)

        if len(faces) == 1 and self.count < self.target_samples:
            (x, y, w, h) = faces[0]
            face_crop = gray[y:y + h, x:x + w]
            face_crop = cv2.resize(face_crop, (200, 200))

            self.count += 1
            filename = os.path.join(self.save_dir, f"{self.count}.jpg")
            cv2.imwrite(filename, face_crop)

            # --- HUD lock-on visuals ---
            _draw_corner_brackets(glow, x, y, w, h, NEON_CYAN, thickness=3)
            _draw_corner_brackets(annotated, x, y, w, h, NEON_CYAN, thickness=2)
            _draw_reticle(glow, x, y, w, h, NEON_CYAN, self._tick)
            _draw_scanline(glow, x, y, w, h, NEON_MAGENTA, self._tick)

            progress = self.count / self.target_samples
            bar_w = w
            bar_h = 6
            bar_x, bar_y = x, y + h + 14
            cv2.rectangle(annotated, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                          NEON_CYAN_DIM, 1, cv2.LINE_AA)
            fill_w = int(bar_w * progress)
            if fill_w > 0:
                cv2.rectangle(glow, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h),
                              NEON_CYAN, -1)
                cv2.rectangle(annotated, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h),
                              NEON_CYAN, -1)

            label = f"ID:{self.student_id}  LOCK  [{self.count:02d}/{self.target_samples}]"
            _neon_text(annotated, glow, label, (x, y - 14), NEON_CYAN, scale=0.55)

        elif len(faces) > 1:
            annotated = _hud_panel(annotated, 10, 10, 420, 40)
            _neon_text(annotated, glow, "! MULTI-TARGET INTERFERENCE - ISOLATE ONE FACE",
                       (24, 36), NEON_RED, scale=0.55)
            for (x, y, w, h) in faces:
                _draw_corner_brackets(glow, x, y, w, h, NEON_RED, thickness=2)
                _draw_corner_brackets(annotated, x, y, w, h, NEON_RED, thickness=1)

        elif len(faces) == 0:
            annotated = _hud_panel(annotated, 10, 10, 300, 40)
            sweep = int(abs(np.sin(self._tick / 15.0)) * fw)
            cv2.line(glow, (sweep, 0), (sweep, fh), NEON_AMBER, 2, cv2.LINE_AA)
            _neon_text(annotated, glow, "SEARCHING FOR SIGNAL...", (24, 36),
                       NEON_AMBER, scale=0.55)

        # Bloom pass: blur the glow sources and add them back on top of the frame
        annotated = _blend_glow(annotated, glow)

        # Outer frame border + REC indicator for that "camera HUD" enclosure feel
        cv2.rectangle(annotated, (2, 2), (fw - 3, fh - 3), NEON_CYAN_DIM, 1, cv2.LINE_AA)
        cv2.putText(annotated, f"REC {'.' * (1 + self._tick // 10 % 3)}",
                    (fw - 110, fh - 14), FONT, 0.5, NEON_MAGENTA, 1, cv2.LINE_AA)

        is_done = self.count >= self.target_samples
        return annotated, is_done, self.count
