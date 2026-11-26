"""
train_module.py
Trains an OpenCV LBPH (Local Binary Patterns Histograms) face recognizer
using the images collected in dataset/<student_id>/*.jpg
"""

import cv2
import os
import numpy as np


TRAINER_PATH = os.path.join("trainer", "trainer.yml")


def train_model(dataset_dir="dataset", trainer_path=TRAINER_PATH):
    """
    Walks the dataset directory (one subfolder per student_id), builds
    training arrays, and fits an LBPH recognizer. Returns (success, message).
    """
    if not os.path.isdir(dataset_dir) or not os.listdir(dataset_dir):
        return False, "No training data found. Please register at least one student first."

    recognizer = cv2.face.LBPHFaceRecognizer_create()

    face_samples = []
    labels = []

    for student_folder in os.listdir(dataset_dir):
        folder_path = os.path.join(dataset_dir, student_folder)
        if not os.path.isdir(folder_path):
            continue
        try:
            student_id = int(student_folder)
        except ValueError:
            continue

        for img_name in os.listdir(folder_path):
            img_path = os.path.join(folder_path, img_name)
            gray_img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if gray_img is None:
                continue
            face_samples.append(np.array(gray_img, dtype="uint8"))
            labels.append(student_id)

    if len(face_samples) == 0:
        return False, "No valid face images found in dataset."

    recognizer.train(face_samples, np.array(labels))
    os.makedirs(os.path.dirname(trainer_path), exist_ok=True)
    recognizer.write(trainer_path)

    num_students = len(set(labels))
    return True, f"Model trained successfully on {len(face_samples)} images from {num_students} student(s)."
