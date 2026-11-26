# AI Attendance System using Computer Vision

A desktop application that automates attendance using real-time face recognition.
Built with **Python, OpenCV (LBPH face recognizer), SQLite, and CustomTkinter**
for a modern, professional-looking GUI.

---

## ✨ Features

- **Modern dashboard UI** — dark-themed sidebar navigation, live stat cards, and tables (built with CustomTkinter)
- **Student registration** — capture 60 face samples per student directly from the webcam with live progress
- **One-click model training** — trains an OpenCV LBPH face recognizer on all registered students
- **Real-time attendance marking** — live camera feed with bounding boxes, names, and confidence scores
- **Proxy/duplicate prevention** — each student can only be marked present once per day
- **Attendance records viewer** — sortable table of every attendance entry, with **CSV export**
- **Reports & analytics** — bar chart of total attendance per student (Matplotlib)
- **Student management** — view, delete students, and retrain the model after changes
- **SQLite database** — structured, queryable storage instead of flat files (`attendance_system.db`)

---

## 🗂 Project Structure

```
ai_attendance_system/
├── main.py                 # GUI application (entry point)
├── database.py              # SQLite database layer (students + attendance)
├── face_utils.py             # Shared Haar Cascade face detection helpers
├── capture_module.py         # Captures face samples for new students
├── train_module.py           # Trains the LBPH recognizer
├── recognizer_module.py      # Real-time recognition + attendance marking
├── requirements.txt
├── dataset/                  # Captured face images (auto-created, one folder per student ID)
├── trainer/                  # Trained model file (trainer.yml)
└── exports/                  # CSV exports of attendance records
```

---

## ⚙️ Setup

1. **Requirements:** Python 3.9–3.11, and a webcam.

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   > Note: `opencv-contrib-python` (not plain `opencv-python`) is required — it includes
   > the `cv2.face` module used for the LBPH recognizer.

3. **Run the app:**
   ```bash
   python main.py
   ```

---

## 🚀 How to Use

1. **Register Student** → enter Name, Roll No, Department → click **Start Capture** →
   look at the camera and move your head slightly until 60 samples are collected.
2. Click **Train Model Now** (or use **Manage Students → Retrain Model** after adding
   multiple students).
3. Go to **Take Attendance** → click **Start Camera**. Recognized faces are
   automatically marked present (once per day per person) and appear in the live log.
4. **Attendance Records** → view all entries, filter visually, or **Export to CSV**.
5. **Reports** → view a bar chart of total attendance per student.
6. **Manage Students** → delete a student's record (also retrain afterward).

---

## 🧠 How the Recognition Works

1. **Detection:** OpenCV's Haar Cascade classifier locates faces in each frame.
2. **Recognition:** Each detected face is resized to 200×200 grayscale and passed to an
   **LBPH (Local Binary Patterns Histograms) recognizer**, which compares it against
   the trained model and returns a predicted student ID + a distance score (lower = better match).
3. **Decision:** Matches below a confidence-distance threshold (default `70`) are accepted;
   otherwise the face is labeled "Unknown."
4. **Logging:** On a confident match, `database.py` inserts an attendance row with a
   `UNIQUE(student_id, date)` constraint — this is what prevents duplicate/proxy marking
   for the same day.

---

## 📈 Suggested Future Enhancements (also good viva talking points)

- Replace LBPH with a deep-learning embedding model (e.g., FaceNet/ArcFace via `face_recognition`
  or `insightface`) for higher accuracy at scale.
- **Anti-spoofing:** add liveness detection (blink detection or a lightweight CNN) to
  block photo/video spoofing attempts.
- **Mask detection:** flag or reject recognition when a mask is detected.
- **Cloud sync:** push attendance records to Firebase/Supabase for multi-device access.
- **Mobile companion app** for students to view their own attendance history.
- Email/SMS notification to admins for daily attendance summaries.

---

## 🎓 Why This Design (for presentation/viva)

- **SQLite over CSV/Excel:** enables relational queries (joins for per-student summaries),
  data integrity via constraints (duplicate prevention), and easy scaling.
- **LBPH over deep learning:** trains in seconds on CPU with no GPU or large dependency
  (like `dlib`) required — ideal for a self-contained academic project, while still
  demonstrating the full computer vision pipeline (detection → preprocessing → recognition).
- **CustomTkinter over plain Tkinter:** gives a modern, dark-themed, professional UI
  without needing a web framework, while staying pure Python and easy to run/demo offline.
