
from pathlib import Path
from datetime import datetime
import sqlite3


# Lokasi database berada di folder yang sama dengan file Python ini.
DB_PATH = Path(__file__).resolve().parent / "drowsiness_history.db"


def current_time():
    """Mengambil waktu lokal komputer beserta informasi zona waktunya."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def get_connection():
    """Membuat koneksi ke database SQLite."""
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row

    # Mengaktifkan pemeriksaan foreign key pada setiap koneksi.
    conn.execute("PRAGMA foreign_keys = ON")

    return conn


def init_db():
    """Membuat tabel database apabila belum tersedia."""
    conn = get_connection()

    try:
        conn.execute("PRAGMA journal_mode = WAL")

        conn.executescript("""
        CREATE TABLE IF NOT EXISTS sessions (
            id_session INTEGER PRIMARY KEY AUTOINCREMENT,
            waktu_mulai TEXT NOT NULL,
            waktu_selesai TEXT,
            nama_model TEXT NOT NULL,
            indeks_kamera INTEGER NOT NULL,
            window_seconds REAL NOT NULL,
            calibration_seconds REAL NOT NULL,
            smoothing_count INTEGER NOT NULL,
            alarm_threshold REAL NOT NULL,
            status TEXT NOT NULL DEFAULT 'running'
                CHECK(status IN ('running', 'completed', 'interrupted'))
        );

        CREATE TABLE IF NOT EXISTS detection_events (
            id_event INTEGER PRIMARY KEY AUTOINCREMENT,
            id_session INTEGER NOT NULL,
            waktu_kejadian TEXT NOT NULL,
            jenis_kejadian TEXT NOT NULL
                CHECK(jenis_kejadian IN ('drowsiness_alarm', 'yawn')),
            peluang_kantuk REAL
                CHECK(
                    peluang_kantuk IS NULL OR
                    peluang_kantuk BETWEEN 0 AND 1
                ),

            FOREIGN KEY (id_session)
                REFERENCES sessions(id_session)
                ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_events_session_time
        ON detection_events(id_session, waktu_kejadian);
        """)

        conn.commit()

    finally:
        conn.close()


def create_session(
    nama_model,
    indeks_kamera,
    window_seconds,
    calibration_seconds,
    smoothing_count,
    alarm_threshold
):
    """Menyimpan sesi deteksi baru dan mengembalikan ID sesi."""

    conn = get_connection()

    try:
        cursor = conn.execute("""
            INSERT INTO sessions (
                waktu_mulai,
                nama_model,
                indeks_kamera,
                window_seconds,
                calibration_seconds,
                smoothing_count,
                alarm_threshold,
                status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, 'running')
        """, (
            current_time(),
            str(nama_model),
            int(indeks_kamera),
            float(window_seconds),
            float(calibration_seconds),
            int(smoothing_count),
            float(alarm_threshold)
        ))

        conn.commit()
        return cursor.lastrowid

    finally:
        conn.close()


def add_detection_event(
    id_session,
    jenis_kejadian,
    peluang_kantuk=None
):
    """Mencatat kejadian alarm kantuk atau menguap."""

    valid_events = ('drowsiness_alarm', 'yawn')

    if jenis_kejadian not in valid_events:
        raise ValueError("Jenis kejadian tidak valid.")

    if peluang_kantuk is not None:
        peluang_kantuk = float(peluang_kantuk)

        if not 0 <= peluang_kantuk <= 1:
            raise ValueError("Peluang kantuk harus antara 0 dan 1.")

    conn = get_connection()

    try:
        conn.execute("""
            INSERT INTO detection_events (
                id_session,
                waktu_kejadian,
                jenis_kejadian,
                peluang_kantuk
            )
            VALUES (?, ?, ?, ?)
        """, (
            int(id_session),
            current_time(),
            jenis_kejadian,
            peluang_kantuk
        ))

        conn.commit()

    finally:
        conn.close()


def finish_session(id_session, status='completed'):
    """Mencatat waktu dan status akhir sesi."""

    if status not in ('completed', 'interrupted'):
        raise ValueError("Status sesi tidak valid.")

    conn = get_connection()

    try:
        conn.execute("""
            UPDATE sessions
            SET waktu_selesai = ?, status = ?
            WHERE id_session = ?
        """, (
            current_time(),
            status,
            int(id_session)
        ))

        conn.commit()

    finally:
        conn.close()


def get_recent_events(limit=20):
    """Mengambil kejadian terbaru dari seluruh sesi."""

    conn = get_connection()

    try:
        rows = conn.execute("""
            SELECT
                e.id_event,
                e.id_session,
                e.waktu_kejadian,
                e.jenis_kejadian,
                e.peluang_kantuk
            FROM detection_events e
            ORDER BY e.id_event DESC
            LIMIT ?
        """, (int(limit),)).fetchall()

        return [dict(row) for row in rows]

    finally:
        conn.close()


def get_recent_sessions(limit=10):
    """Mengambil daftar sesi terbaru."""

    conn = get_connection()

    try:
        rows = conn.execute("""
            SELECT *
            FROM sessions
            ORDER BY id_session DESC
            LIMIT ?
        """, (int(limit),)).fetchall()

        return [dict(row) for row in rows]

    finally:
        conn.close()
