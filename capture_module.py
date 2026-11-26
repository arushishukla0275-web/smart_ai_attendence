"""
capture_module.py
Handles capturing face samples for a newly registered student.
Designed to be driven frame-by-frame by the GUI's video loop.
"""

import cv2
import os
from face_utils import get_face_detector, detect_faces


class FaceCapture:
    def __init__(self, student_id, target_samples=60):
        self.student_id = student_id
        self.target_samples = target_samples
        self.count = 0
        self.detector = get_face_detector()
        self.save_dir = os.path.join("dataset", str(student_id))
        os.makedirs(self.save_dir, exist_ok=True)

    def process_frame(self, frame):
        """
        Takes a BGR frame, detects a face, saves a grayscale crop if a good
        single-face frame is found. Returns (annotated_frame, is_done).
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detect_faces(gray, self.detector)

        annotated = frame.copy()

        if len(faces) == 1 and self.count < self.target_samples:
            (x, y, w, h) = faces[0]
            face_crop = gray[y:y + h, x:x + w]
            face_crop = cv2.resize(face_crop, (200, 200))

            self.count += 1
            filename = os.path.join(self.save_dir, f"{self.count}.jpg")
            cv2.imwrite(filename, face_crop)

            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 200, 0), 2)
            cv2.putText(
                annotated, f"Capturing {self.count}/{self.target_samples}",
                (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2
            )
        elif len(faces) > 1:
            cv2.putText(
                annotated, "Only one face should be visible",
                (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2
            )
        elif len(faces) == 0:
            cv2.putText(
                annotated, "No face detected",
                (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2
            )

        is_done = self.count >= self.target_samples
        return annotated, is_done, self.count
