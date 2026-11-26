"""
database.py
Handles all SQLite database operations for the AI Attendance System:
- Student registration records
- Attendance logs
"""

import sqlite3
from datetime import datetime, date

DB_PATH = "attendance_system.db"


class Database:
    def __init__(self, db_path=DB_PATH):
        self.db_path = db_path
        self._init_tables()

    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_tables(self):
        conn = self._connect()
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                roll_no TEXT UNIQUE NOT NULL,
                department TEXT,
                registered_on TEXT NOT NULL,
                sample_count INTEGER DEFAULT 0
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                roll_no TEXT NOT NULL,
                att_date TEXT NOT NULL,
                att_time TEXT NOT NULL,
                confidence REAL,
                FOREIGN KEY (student_id) REFERENCES students (id),
                UNIQUE(student_id, att_date)
            )
        """)
        conn.commit()
        conn.close()

    # ---------------- Student operations ----------------

    def add_student(self, name, roll_no, department):
        conn = self._connect()
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO students (name, roll_no, department, registered_on) VALUES (?, ?, ?, ?)",
            (name, roll_no, department, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )
        conn.commit()
        student_id = cur.lastrowid
        conn.close()
        return student_id

    def update_sample_count(self, student_id, count):
        conn = self._connect()
        cur = conn.cursor()
        cur.execute("UPDATE students SET sample_count = ? WHERE id = ?", (count, student_id))
        conn.commit()
        conn.close()

    def get_all_students(self):
        conn = self._connect()
        cur = conn.cursor()
        cur.execute("SELECT * FROM students ORDER BY name ASC")
        rows = cur.fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def get_student_by_roll(self, roll_no):
        conn = self._connect()
        cur = conn.cursor()
        cur.execute("SELECT * FROM students WHERE roll_no = ?", (roll_no,))
        row = cur.fetchone()
        conn.close()
        return dict(row) if row else None

    def get_student_by_id(self, student_id):
        conn = self._connect()
        cur = conn.cursor()
        cur.execute("SELECT * FROM students WHERE id = ?", (student_id,))
        row = cur.fetchone()
        conn.close()
        return dict(row) if row else None

    def delete_student(self, student_id):
        conn = self._connect()
        cur = conn.cursor()
        cur.execute("DELETE FROM students WHERE id = ?", (student_id,))
        cur.execute("DELETE FROM attendance WHERE student_id = ?", (student_id,))
        conn.commit()
        conn.close()

    def count_students(self):
        conn = self._connect()
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) as c FROM students")
        c = cur.fetchone()["c"]
        conn.close()
        return c

    # ---------------- Attendance operations ----------------

    def mark_attendance(self, student_id, name, roll_no, confidence):
        """Marks attendance once per student per day. Returns True if newly marked, False if duplicate."""
        today = date.today().strftime("%Y-%m-%d")
        now_time = datetime.now().strftime("%H:%M:%S")
        conn = self._connect()
        cur = conn.cursor()
        try:
            cur.execute(
                "INSERT INTO attendance (student_id, name, roll_no, att_date, att_time, confidence) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (student_id, name, roll_no, today, now_time, confidence),
            )
            conn.commit()
            marked = True
        except sqlite3.IntegrityError:
            marked = False
        conn.close()
        return marked

    def get_today_attendance(self):
        today = date.today().strftime("%Y-%m-%d")
        return self.get_attendance_by_date(today)

    def get_attendance_by_date(self, date_str):
        conn = self._connect()
        cur = conn.cursor()
        cur.execute(
            "SELECT * FROM attendance WHERE att_date = ? ORDER BY att_time ASC", (date_str,)
        )
        rows = cur.fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def get_all_attendance(self):
        conn = self._connect()
        cur = conn.cursor()
        cur.execute("SELECT * FROM attendance ORDER BY att_date DESC, att_time DESC")
        rows = cur.fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def get_attendance_count_today(self):
        return len(self.get_today_attendance())

    def get_attendance_summary_per_student(self):
        """Returns attendance count per student, for reports/charts."""
        conn = self._connect()
        cur = conn.cursor()
        cur.execute("""
            SELECT s.name, s.roll_no, COUNT(a.id) as days_present
            FROM students s
            LEFT JOIN attendance a ON s.id = a.student_id
            GROUP BY s.id
            ORDER BY days_present DESC
        """)
        rows = cur.fetchall()
        conn.close()
        return [dict(r) for r in rows]
