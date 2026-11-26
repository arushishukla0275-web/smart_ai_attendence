"""
main.py
AI Attendance System using Computer Vision — Main Application

A modern desktop GUI (CustomTkinter) tying together:
- Student registration with webcam face-sample capture
- LBPH model training
- Real-time face recognition attendance marking
- Attendance records viewer + CSV export
- Simple analytics/reports

Run with:  python main.py
"""

import os
import csv
import threading
from datetime import datetime

import cv2
import customtkinter as ctk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk

from database import Database
from capture_module import FaceCapture
from train_module import train_model
from recognizer_module import FaceRecognizer
from face_utils import ensure_dirs

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

ACCENT = "#3B82F6"
BG_DARK = "#1a1a1f"
CARD_BG = "#232329"
SUCCESS = "#22c55e"
DANGER = "#ef4444"


class AttendanceApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        ensure_dirs()
        self.db = Database()
        self.recognizer = FaceRecognizer(self.db)

        self.title("AI Attendance System — Computer Vision")
        self.geometry("1200x720")
        self.minsize(1000, 650)

        # Shared camera state
        self.cap = None
        self.capture_job = None
        self.mode = None  # "register" or "attendance"
        self.face_capture = None
        self.recognized_log = []

        self._build_layout()
        self.show_dashboard()

    # ---------------------------------------------------------------
    # Layout
    # ---------------------------------------------------------------
    def _build_layout(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Sidebar
        self.sidebar = ctk.CTkFrame(self, width=220, corner_radius=0, fg_color=CARD_BG)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_rowconfigure(8, weight=1)

        ctk.CTkLabel(
            self.sidebar, text="📷 AI Attendance",
            font=ctk.CTkFont(size=20, weight="bold")
        ).grid(row=0, column=0, padx=20, pady=(24, 4), sticky="w")
        ctk.CTkLabel(
            self.sidebar, text="Computer Vision Edition", text_color="gray60",
            font=ctk.CTkFont(size=12)
        ).grid(row=1, column=0, padx=20, pady=(0, 20), sticky="w")

        nav_items = [
            ("🏠  Dashboard", self.show_dashboard),
            ("➕  Register Student", self.show_register),
            ("🎥  Take Attendance", self.show_attendance),
            ("📋  Attendance Records", self.show_records),
            ("📊  Reports", self.show_reports),
            ("👥  Manage Students", self.show_manage),
        ]
        self.nav_buttons = []
        for i, (label, cmd) in enumerate(nav_items):
            btn = ctk.CTkButton(
                self.sidebar, text=label, anchor="w", height=42,
                fg_color="transparent", hover_color="#2f2f38",
                font=ctk.CTkFont(size=14), command=cmd
            )
            btn.grid(row=i + 2, column=0, padx=12, pady=3, sticky="ew")
            self.nav_buttons.append(btn)

        ctk.CTkLabel(
            self.sidebar, text="Model status:", text_color="gray50", font=ctk.CTkFont(size=11)
        ).grid(row=9, column=0, padx=20, pady=(10, 0), sticky="w")
        self.model_status_label = ctk.CTkLabel(
            self.sidebar,
            text="✅ Trained" if self.recognizer.model_loaded else "⚠️ Not trained",
            text_color=SUCCESS if self.recognizer.model_loaded else "#f59e0b",
            font=ctk.CTkFont(size=12, weight="bold")
        )
        self.model_status_label.grid(row=10, column=0, padx=20, pady=(0, 20), sticky="w")

        # Main content area
        self.content = ctk.CTkFrame(self, fg_color=BG_DARK, corner_radius=0)
        self.content.grid(row=0, column=1, sticky="nsew")
        self.content.grid_rowconfigure(0, weight=1)
        self.content.grid_columnconfigure(0, weight=1)

        self.current_frame = None

    def _clear_content(self):
        self._stop_camera()
        if self.current_frame is not None:
            self.current_frame.destroy()

    def _set_frame(self, frame):
        self.current_frame = frame
        frame.grid(row=0, column=0, sticky="nsew", padx=30, pady=25)

    # ---------------------------------------------------------------
    # Camera helpers (shared by Register + Attendance pages)
    # ---------------------------------------------------------------
    def _start_camera(self):
        if self.cap is None or not self.cap.isOpened():
            self.cap = cv2.VideoCapture(0)

    def _stop_camera(self):
        if self.capture_job is not None:
            self.after_cancel(self.capture_job)
            self.capture_job = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.mode = None

    def _cv2_to_ctk_image(self, frame, size=(640, 480)):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        return ctk.CTkImage(light_image=img, dark_image=img, size=size)

    # ---------------------------------------------------------------
    # DASHBOARD
    # ---------------------------------------------------------------
    def show_dashboard(self):
        self._clear_content()
        frame = ctk.CTkFrame(self.content, fg_color="transparent")
        self._set_frame(frame)
        frame.grid_columnconfigure((0, 1, 2), weight=1)

        ctk.CTkLabel(
            frame, text="Dashboard", font=ctk.CTkFont(size=26, weight="bold")
        ).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 20))

        total_students = self.db.count_students()
        today_count = self.db.get_attendance_count_today()
        rate = round((today_count / total_students * 100), 1) if total_students else 0.0

        cards = [
            ("Registered Students", total_students, "👥"),
            ("Present Today", today_count, "✅"),
            ("Today's Attendance Rate", f"{rate}%", "📈"),
        ]
        for i, (label, value, icon) in enumerate(cards):
            card = ctk.CTkFrame(frame, fg_color=CARD_BG, corner_radius=14)
            card.grid(row=1, column=i, padx=10, pady=10, sticky="nsew")
            ctk.CTkLabel(card, text=icon, font=ctk.CTkFont(size=28)).pack(anchor="w", padx=20, pady=(20, 0))
            ctk.CTkLabel(card, text=str(value), font=ctk.CTkFont(size=30, weight="bold")).pack(anchor="w", padx=20)
            ctk.CTkLabel(card, text=label, text_color="gray60").pack(anchor="w", padx=20, pady=(0, 20))

        ctk.CTkLabel(
            frame, text="Today's Attendance Log", font=ctk.CTkFont(size=18, weight="bold")
        ).grid(row=2, column=0, columnspan=3, sticky="w", pady=(30, 10))

        table_frame = ctk.CTkFrame(frame, fg_color=CARD_BG, corner_radius=12)
        table_frame.grid(row=3, column=0, columnspan=3, sticky="nsew", pady=(0, 10))
        frame.grid_rowconfigure(3, weight=1)

        columns = ("name", "roll_no", "time", "confidence")
        tree = self._make_treeview(table_frame, columns,
                                    ["Name", "Roll No", "Time", "Confidence"])
        for row in self.db.get_today_attendance():
            tree.insert("", "end", values=(row["name"], row["roll_no"], row["att_time"], f"{row['confidence']}%"))

    # ---------------------------------------------------------------
    # REGISTER STUDENT
    # ---------------------------------------------------------------
    def show_register(self):
        self._clear_content()
        frame = ctk.CTkFrame(self.content, fg_color="transparent")
        self._set_frame(frame)
        frame.grid_columnconfigure(1, weight=1)
        frame.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(
            frame, text="Register New Student", font=ctk.CTkFont(size=26, weight="bold")
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 20))

        # Form panel
        form = ctk.CTkFrame(frame, fg_color=CARD_BG, corner_radius=14, width=320)
        form.grid(row=1, column=0, sticky="nsew", padx=(0, 15))

        ctk.CTkLabel(form, text="Student Details", font=ctk.CTkFont(size=16, weight="bold")).pack(
            anchor="w", padx=20, pady=(20, 10))

        name_entry = ctk.CTkEntry(form, placeholder_text="Full Name", width=260)
        name_entry.pack(padx=20, pady=8)
        roll_entry = ctk.CTkEntry(form, placeholder_text="Roll No / Employee ID", width=260)
        roll_entry.pack(padx=20, pady=8)
        dept_entry = ctk.CTkEntry(form, placeholder_text="Department / Class", width=260)
        dept_entry.pack(padx=20, pady=8)

        progress = ctk.CTkProgressBar(form, width=260)
        progress.set(0)
        progress.pack(padx=20, pady=(20, 5))
        status_label = ctk.CTkLabel(form, text="Fill details, then start capture.", text_color="gray60",
                                     wraplength=260, justify="left")
        status_label.pack(padx=20, pady=(0, 15))

        # Video panel
        video_label = ctk.CTkLabel(frame, text="Camera preview will appear here", fg_color=CARD_BG,
                                    corner_radius=14, width=640, height=480)
        video_label.grid(row=1, column=1, sticky="nsew")

        state = {"student_id": None}

        def start_capture():
            name, roll, dept = name_entry.get().strip(), roll_entry.get().strip(), dept_entry.get().strip()
            if not name or not roll:
                messagebox.showwarning("Missing info", "Name and Roll No are required.")
                return
            if self.db.get_student_by_roll(roll):
                messagebox.showwarning("Duplicate", f"Roll No '{roll}' is already registered.")
                return

            student_id = self.db.add_student(name, roll, dept)
            state["student_id"] = student_id
            self.face_capture = FaceCapture(student_id, target_samples=60)
            self.mode = "register"
            self._start_camera()
            capture_btn.configure(state="disabled")
            status_label.configure(text="Capturing... look at the camera and move your head slightly.")
            self._register_loop(video_label, progress, status_label, capture_btn,
                                 name_entry, roll_entry, dept_entry)

        capture_btn = ctk.CTkButton(form, text="Start Capture (60 samples)", command=start_capture)
        capture_btn.pack(padx=20, pady=(0, 20), fill="x")

    def _register_loop(self, video_label, progress, status_label, capture_btn,
                        name_entry, roll_entry, dept_entry):
        if self.cap is None or self.mode != "register":
            return
        ret, frame = self.cap.read()
        if ret:
            annotated, is_done, count = self.face_capture.process_frame(frame)
            progress.set(count / self.face_capture.target_samples)
            ctk_img = self._cv2_to_ctk_image(annotated)
            video_label.configure(image=ctk_img, text="")
            video_label.image = ctk_img

            if is_done:
                student_id = self.face_capture.student_id
                self.db.update_sample_count(student_id, count)
                self._stop_camera()
                status_label.configure(
                    text="Capture complete! Go to Reports/Manage to retrain the model, "
                         "or click below to train now.",
                    text_color=SUCCESS
                )
                capture_btn.configure(state="normal", text="Register Another", command=self.show_register)

                train_btn = ctk.CTkButton(
                    status_label.master, text="Train Model Now", fg_color=SUCCESS,
                    hover_color="#16a34a", command=self._train_model_async
                )
                train_btn.pack(padx=20, pady=(0, 15), fill="x")
                return

        self.capture_job = self.after(20, lambda: self._register_loop(
            video_label, progress, status_label, capture_btn, name_entry, roll_entry, dept_entry))

    def _train_model_async(self):
        def run():
            success, msg = train_model()
            if success:
                self.recognizer.reload_model()
                self.model_status_label.configure(text="✅ Trained", text_color=SUCCESS)
            self.after(0, lambda: messagebox.showinfo("Training", msg))
        threading.Thread(target=run, daemon=True).start()

    # ---------------------------------------------------------------
    # TAKE ATTENDANCE
    # ---------------------------------------------------------------
    def show_attendance(self):
        self._clear_content()
        frame = ctk.CTkFrame(self.content, fg_color="transparent")
        self._set_frame(frame)
        frame.grid_columnconfigure(0, weight=3)
        frame.grid_columnconfigure(1, weight=2)
        frame.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(
            frame, text="Take Attendance", font=ctk.CTkFont(size=26, weight="bold")
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 20))

        video_label = ctk.CTkLabel(frame, text="Camera preview will appear here", fg_color=CARD_BG,
                                    corner_radius=14, width=640, height=480)
        video_label.grid(row=1, column=0, sticky="nsew", padx=(0, 15))

        side = ctk.CTkFrame(frame, fg_color=CARD_BG, corner_radius=14)
        side.grid(row=1, column=1, sticky="nsew")

        ctk.CTkLabel(side, text="Recognized Just Now", font=ctk.CTkFont(size=16, weight="bold")).pack(
            anchor="w", padx=20, pady=(20, 10))

        log_box = ctk.CTkTextbox(side, width=280, height=380, font=ctk.CTkFont(size=13))
        log_box.pack(padx=20, pady=(0, 10), fill="both", expand=True)
        log_box.configure(state="disabled")

        def toggle_camera():
            if self.mode == "attendance":
                self._stop_camera()
                toggle_btn.configure(text="Start Camera", fg_color=ACCENT)
                video_label.configure(image=None, text="Camera stopped")
            else:
                if not self.recognizer.model_loaded:
                    messagebox.showwarning(
                        "No model", "No trained model found. Please register a student and train the model first.")
                    return
                self.mode = "attendance"
                self._start_camera()
                toggle_btn.configure(text="Stop Camera", fg_color=DANGER)
                self._attendance_loop(video_label, log_box)

        toggle_btn = ctk.CTkButton(frame, text="Start Camera", command=toggle_camera, fg_color=ACCENT)
        toggle_btn.grid(row=2, column=0, sticky="w", pady=(15, 0))

    def _attendance_loop(self, video_label, log_box):
        if self.cap is None or self.mode != "attendance":
            return
        ret, frame = self.cap.read()
        if ret:
            annotated, events = self.recognizer.process_frame(frame)
            ctk_img = self._cv2_to_ctk_image(annotated)
            video_label.configure(image=ctk_img, text="")
            video_label.image = ctk_img

            for e in events:
                if e["newly_marked"]:
                    ts = datetime.now().strftime("%H:%M:%S")
                    log_box.configure(state="normal")
                    log_box.insert("1.0", f"✅ {e['name']} ({e['roll_no']}) — {ts}\n")
                    log_box.configure(state="disabled")

        self.capture_job = self.after(20, lambda: self._attendance_loop(video_label, log_box))

    # ---------------------------------------------------------------
    # RECORDS
    # ---------------------------------------------------------------
    def show_records(self):
        self._clear_content()
        frame = ctk.CTkFrame(self.content, fg_color="transparent")
        self._set_frame(frame)
        frame.grid_columnconfigure(0, weight=1)
        frame.grid_rowconfigure(2, weight=1)

        ctk.CTkLabel(
            frame, text="Attendance Records", font=ctk.CTkFont(size=26, weight="bold")
        ).grid(row=0, column=0, sticky="w", pady=(0, 20))

        toolbar = ctk.CTkFrame(frame, fg_color="transparent")
        toolbar.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        export_btn = ctk.CTkButton(toolbar, text="⬇ Export to CSV", command=self._export_csv)
        export_btn.pack(side="left")

        table_frame = ctk.CTkFrame(frame, fg_color=CARD_BG, corner_radius=12)
        table_frame.grid(row=2, column=0, sticky="nsew")

        columns = ("name", "roll_no", "date", "time", "confidence")
        tree = self._make_treeview(table_frame, columns,
                                    ["Name", "Roll No", "Date", "Time", "Confidence"])
        for row in self.db.get_all_attendance():
            tree.insert("", "end", values=(row["name"], row["roll_no"], row["att_date"],
                                            row["att_time"], f"{row['confidence']}%"))

    def _export_csv(self):
        records = self.db.get_all_attendance()
        if not records:
            messagebox.showinfo("No data", "There are no attendance records to export.")
            return
        os.makedirs("exports", exist_ok=True)
        filename = os.path.join("exports", f"attendance_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
        with open(filename, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["name", "roll_no", "att_date", "att_time", "confidence"])
            writer.writeheader()
            for r in records:
                writer.writerow({k: r[k] for k in ["name", "roll_no", "att_date", "att_time", "confidence"]})
        messagebox.showinfo("Exported", f"Attendance exported to:\n{os.path.abspath(filename)}")

    # ---------------------------------------------------------------
    # REPORTS
    # ---------------------------------------------------------------
    def show_reports(self):
        self._clear_content()
        frame = ctk.CTkFrame(self.content, fg_color="transparent")
        self._set_frame(frame)
        frame.grid_columnconfigure(0, weight=1)
        frame.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(
            frame, text="Reports & Analytics", font=ctk.CTkFont(size=26, weight="bold")
        ).grid(row=0, column=0, sticky="w", pady=(0, 20))

        data = self.db.get_attendance_summary_per_student()
        chart_frame = ctk.CTkFrame(frame, fg_color=CARD_BG, corner_radius=14)
        chart_frame.grid(row=1, column=0, sticky="nsew")

        if not data:
            ctk.CTkLabel(chart_frame, text="No data yet. Register students and mark attendance to see reports.",
                         text_color="gray60").pack(padx=30, pady=30)
            return

        names = [d["name"] for d in data]
        counts = [d["days_present"] for d in data]

        fig, ax = plt.subplots(figsize=(8, 4.5), facecolor=CARD_BG)
        ax.set_facecolor(CARD_BG)
        bars = ax.bar(names, counts, color=ACCENT)
        ax.set_ylabel("Days Present", color="white")
        ax.set_title("Total Attendance per Student", color="white")
        ax.tick_params(colors="white", rotation=30)
        for spine in ax.spines.values():
            spine.set_color("gray")
        fig.tight_layout()

        canvas = FigureCanvasTkAgg(fig, master=chart_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=20, pady=20)

    # ---------------------------------------------------------------
    # MANAGE STUDENTS
    # ---------------------------------------------------------------
    def show_manage(self):
        self._clear_content()
        frame = ctk.CTkFrame(self.content, fg_color="transparent")
        self._set_frame(frame)
        frame.grid_columnconfigure(0, weight=1)
        frame.grid_rowconfigure(2, weight=1)

        ctk.CTkLabel(
            frame, text="Manage Students", font=ctk.CTkFont(size=26, weight="bold")
        ).grid(row=0, column=0, sticky="w", pady=(0, 20))

        toolbar = ctk.CTkFrame(frame, fg_color="transparent")
        toolbar.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        ctk.CTkButton(toolbar, text="🔁 Retrain Model", command=self._train_model_async).pack(side="left", padx=(0, 10))
        ctk.CTkButton(toolbar, text="🗑 Delete Selected", fg_color=DANGER, hover_color="#dc2626",
                      command=lambda: self._delete_selected(tree)).pack(side="left")

        table_frame = ctk.CTkFrame(frame, fg_color=CARD_BG, corner_radius=12)
        table_frame.grid(row=2, column=0, sticky="nsew")

        columns = ("id", "name", "roll_no", "department", "samples", "registered_on")
        tree = self._make_treeview(table_frame, columns,
                                    ["ID", "Name", "Roll No", "Department", "Samples", "Registered On"])
        for s in self.db.get_all_students():
            tree.insert("", "end", values=(s["id"], s["name"], s["roll_no"], s["department"],
                                            s["sample_count"], s["registered_on"]))

    def _delete_selected(self, tree):
        selected = tree.selection()
        if not selected:
            messagebox.showinfo("No selection", "Select a student row to delete.")
            return
        item = tree.item(selected[0])
        student_id = item["values"][0]
        name = item["values"][1]
        if messagebox.askyesno("Confirm Delete", f"Delete student '{name}' and all their attendance records?"):
            self.db.delete_student(student_id)
            tree.delete(selected[0])
            messagebox.showinfo("Deleted", f"'{name}' has been removed. Remember to retrain the model.")

    # ---------------------------------------------------------------
    # Shared table builder
    # ---------------------------------------------------------------
    def _make_treeview(self, parent, columns, headings):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Treeview", background=CARD_BG, fieldbackground=CARD_BG,
                         foreground="white", rowheight=28, borderwidth=0)
        style.configure("Treeview.Heading", background="#2a2a32", foreground="white",
                         font=("Segoe UI", 10, "bold"))
        style.map("Treeview", background=[("selected", ACCENT)])

        tree = ttk.Treeview(parent, columns=columns, show="headings", height=15)
        for col, head in zip(columns, headings):
            tree.heading(col, text=head)
            tree.column(col, anchor="center", width=120)
        tree.pack(fill="both", expand=True, padx=10, pady=10)
        return tree

    def on_close(self):
        self._stop_camera()
        self.destroy()


if __name__ == "__main__":
    app = AttendanceApp()
    app.protocol("WM_DELETE_WINDOW", app.on_close)
    app.mainloop()
