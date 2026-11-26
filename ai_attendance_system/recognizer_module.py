"""
recognizer_module.py
Loads the trained LBPH model and performs live face recognition,
frame-by-frame, driven by the GUI's video loop.
"""

import cv2
import os
from face_utils import get_face_detector, detect_faces

TRAINER_PATH = os.path.join("trainer", "trainer.yml")

# Lower LBPH distance = better match. Below this threshold we accept the match.
CONFIDENCE_THRESHOLD = 70


class FaceRecognizer:
    def __init__(self, db):
        self.db = db
        self.detector = get_face_detector()
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.model_loaded = False
        if os.path.exists(TRAINER_PATH):
            self.recognizer.read(TRAINER_PATH)
            self.model_loaded = True

    def reload_model(self):
        if os.path.exists(TRAINER_PATH):
            self.recognizer.read(TRAINER_PATH)
            self.model_loaded = True
            return True
        return False

    def process_frame(self, frame):
        """
        Detects faces, predicts identity for each, draws boxes/labels,
        and marks attendance for confident matches.
        Returns (annotated_frame, list_of_events)
        events: list of dicts {name, roll_no, confidence, newly_marked}
        """
        annotated = frame.copy()
        events = []

        if not self.model_loaded:
            cv2.putText(
                annotated, "No trained model found. Train the model first.",
                (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2
            )
            return annotated, events

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detect_faces(gray, self.detector)

        for (x, y, w, h) in faces:
            face_crop = cv2.resize(gray[y:y + h, x:x + w], (200, 200))
            student_id, distance = self.recognizer.predict(face_crop)

            if distance < CONFIDENCE_THRESHOLD:
                student = self.db.get_student_by_id(student_id)
                if student:
                    confidence_pct = round(max(0.0, 100 - distance), 1)
                    newly_marked = self.db.mark_attendance(
                        student_id, student["name"], student["roll_no"], confidence_pct
                    )
                    label = f"{student['name']} ({confidence_pct}%)"
                    color = (0, 200, 0)
                    events.append({
                        "name": student["name"],
                        "roll_no": student["roll_no"],
                        "confidence": confidence_pct,
                        "newly_marked": newly_marked,
                    })
                else:
                    label = "Unknown"
                    color = (0, 0, 255)
            else:
                label = "Unknown"
                color = (0, 0, 255)

            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                annotated, label, (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
            )

        return annotated, events
