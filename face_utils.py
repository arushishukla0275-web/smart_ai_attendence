"""
face_utils.py
Shared face detection helpers using OpenCV's Haar Cascade classifier.
"""

import cv2
import os

# Prefer the copy bundled directly with this project (works regardless of how
# the local OpenCV install packages its data files). Fall back to OpenCV's
# own data directory if the bundled file is somehow missing.
_LOCAL_CASCADE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "haarcascade_frontalface_default.xml")


def _resolve_cascade_path():
    if os.path.exists(_LOCAL_CASCADE):
        return _LOCAL_CASCADE
    fallback = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    if os.path.exists(fallback):
        return fallback
    raise RuntimeError(
        "Could not find haarcascade_frontalface_default.xml.\n"
        f"Checked: {_LOCAL_CASCADE}\n"
        f"Checked: {fallback}\n"
        "Make sure haarcascade_frontalface_default.xml is in the project folder."
    )


CASCADE_PATH = None  # resolved lazily so import never fails


def get_face_detector():
    global CASCADE_PATH
    CASCADE_PATH = _resolve_cascade_path()
    detector = cv2.CascadeClassifier(CASCADE_PATH)
    if detector.empty():
        raise RuntimeError(
            f"OpenCV failed to load the cascade file at:\n{CASCADE_PATH}\n"
            "The file may be corrupted or truncated — try re-downloading it."
        )
    return detector


def detect_faces(gray_frame, detector):
    """Returns list of (x, y, w, h) bounding boxes for detected faces."""
    faces = detector.detectMultiScale(
        gray_frame,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(80, 80),
    )
    return faces


def ensure_dirs():
    os.makedirs("dataset", exist_ok=True)
    os.makedirs("trainer", exist_ok=True)
    os.makedirs("exports", exist_ok=True)
