# Database Schema & Connection Manager (SQLite)
import json
import sqlite3
from pathlib import Path
from datetime import datetime, timezone

BASE_DIR = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = BASE_DIR / "backend"
DB_PATH = BACKEND_DIR / "database" / "inspection.db"
UPLOADS_DIR = BACKEND_DIR / "uploads"
RESULTS_DIR = BACKEND_DIR / "results"
TRAINING_DIR = BACKEND_DIR / "training_data"
WEIGHTS_DIR = BASE_DIR / "weights"

for _d in (DB_PATH.parent, UPLOADS_DIR, RESULTS_DIR, TRAINING_DIR, WEIGHTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


DEFAULT_SETTINGS = {
    "confidence_threshold": "0.35",
    "iou_threshold": "0.45",
    "active_model": "best.pt",
    "inspection_mode": "auto",  # auto | yolo | patchcore | both
    "yolo_imgsz": "640",
    "patchcore_imgsz": "256",
    "patchcore_threshold": "1.25",
    "use_foreground_isolation": "true",
    "defect_classes": json.dumps([
        "CRACK",
        "MISSING_PART",
        "SCRATCH",
        "DEFORMATION",
        "HOLE_MISALIGNMENT",
        "ASSEMBLY_MISSING",
        "CORROSION_SURFACE",
        "OTHER_DEFECT",
    ]),
    "opencv_canny_low": "60",
    "opencv_canny_high": "160",
    "opencv_min_area": "120",
    "opencv_anomaly_sensitivity": "0.55",
    "camera_facing_mode": "environment",
    "camera_resolution": "1280x720",
    "default_defect_only_mode": "true",
    "default_pixels_per_mm": "0",
    "default_tolerance_mm": "2.0",
    "min_training_images": "10",
    "supabase_url": "https://jjcatkhlwxvdnsrifkxp.supabase.co",
    "supabase_publishable_key": "sb_publishable_PSPkpueR01EY5s5WNY_fAw_tGUQ1XIG",
    "supabase_sync_enabled": "true",
}

DEFAULT_RULES = [
    ("max_allowed_defects", "0", "Maximum confirmed defect count allowed for OK status"),
    ("min_confidence_for_ng", "0.35", "Minimum YOLO/AI confidence to confirm an NG defect"),
    ("low_confidence_review_band", "0.55", "Confidence below this triggers REVIEW warning"),
    ("require_product_id", "true", "Require Product ID for OK verdict"),
    ("require_calibrated_metrology", "false", "Require calibrated mm measurement unless Defect-Only mode is enabled"),
    ("require_model_ready", "true", "Block OK verdict when no trained defect model is available"),
]


def init_db() -> None:
    conn = get_connection()
    cur = conn.cursor()

    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS products (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            product_id TEXT NOT NULL UNIQUE,
            part_number TEXT NOT NULL DEFAULT '',
            product_name TEXT NOT NULL,
            product_category TEXT NOT NULL DEFAULT 'GENERAL',
            material TEXT NOT NULL DEFAULT '',
            work_order TEXT NOT NULL DEFAULT '',
            standard_width_mm REAL,
            standard_height_mm REAL,
            tolerance_mm REAL DEFAULT 2.0,
            pixels_per_mm REAL DEFAULT 0.0,
            defect_only_mode INTEGER NOT NULL DEFAULT 1,
            critical_zones_json TEXT NOT NULL DEFAULT '[]',
            defect_criteria_json TEXT NOT NULL DEFAULT '[]',
            calibration_json TEXT NOT NULL DEFAULT '{}',
            active_models_json TEXT NOT NULL DEFAULT '{}',
            notes TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS inspection_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            inspection_code TEXT NOT NULL UNIQUE,
            product_id TEXT NOT NULL DEFAULT '',
            part_number TEXT NOT NULL DEFAULT '',
            product_name TEXT NOT NULL DEFAULT '',
            material TEXT NOT NULL DEFAULT '',
            work_order TEXT NOT NULL DEFAULT '',
            camera_angle TEXT NOT NULL DEFAULT 'Front',
            original_image_path TEXT NOT NULL,
            annotated_image_path TEXT NOT NULL DEFAULT '',
            multi_angle_paths TEXT NOT NULL DEFAULT '[]',
            decision TEXT NOT NULL DEFAULT 'REVIEW',
            decision_reason TEXT NOT NULL DEFAULT '',
            model_used TEXT NOT NULL DEFAULT '',
            model_ready INTEGER NOT NULL DEFAULT 0,
            defect_count INTEGER NOT NULL DEFAULT 0,
            ok_region_count INTEGER NOT NULL DEFAULT 0,
            avg_confidence REAL NOT NULL DEFAULT 0.0,
            opencv_summary TEXT NOT NULL DEFAULT '{}',
            processing_time_ms REAL NOT NULL DEFAULT 0.0,
            defect_only_mode INTEGER NOT NULL DEFAULT 1,
            synced_supabase INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS detection_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            inspection_id INTEGER NOT NULL,
            class_name TEXT NOT NULL,
            status_tag TEXT NOT NULL DEFAULT 'NOK',
            confidence REAL NOT NULL DEFAULT 0.0,
            bbox_x1 REAL NOT NULL,
            bbox_y1 REAL NOT NULL,
            bbox_x2 REAL NOT NULL,
            bbox_y2 REAL NOT NULL,
            area_px REAL NOT NULL DEFAULT 0.0,
            source TEXT NOT NULL DEFAULT 'yolo',
            FOREIGN KEY (inspection_id) REFERENCES inspection_records(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS measurement_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            inspection_id INTEGER NOT NULL UNIQUE,
            calibrated INTEGER NOT NULL DEFAULT 0,
            defect_only_mode INTEGER NOT NULL DEFAULT 1,
            pixels_per_mm REAL NOT NULL DEFAULT 0.0,
            width_px REAL NOT NULL DEFAULT 0.0,
            height_px REAL NOT NULL DEFAULT 0.0,
            area_px REAL NOT NULL DEFAULT 0.0,
            width_mm REAL,
            height_mm REAL,
            area_mm2 REAL,
            standard_width_mm REAL,
            standard_height_mm REAL,
            tolerance_mm REAL,
            width_deviation_mm REAL,
            height_deviation_mm REAL,
            shape_type TEXT NOT NULL DEFAULT 'Unknown',
            circularity REAL NOT NULL DEFAULT 0.0,
            aspect_ratio REAL NOT NULL DEFAULT 0.0,
            within_tolerance INTEGER,
            summary TEXT NOT NULL DEFAULT '',
            FOREIGN KEY (inspection_id) REFERENCES inspection_records(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS verification_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            inspection_id INTEGER NOT NULL,
            step_number INTEGER NOT NULL,
            rule_key TEXT NOT NULL,
            rule_name TEXT NOT NULL,
            rule_name_th TEXT NOT NULL,
            status TEXT NOT NULL,
            detail TEXT NOT NULL DEFAULT '',
            FOREIGN KEY (inspection_id) REFERENCES inspection_records(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS inspection_rules (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            rule_key TEXT NOT NULL UNIQUE,
            rule_value TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS system_settings (
            setting_key TEXT PRIMARY KEY,
            setting_value TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS training_samples (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            product_id TEXT NOT NULL DEFAULT 'GENERAL',
            image_path TEXT NOT NULL,
            image_width INTEGER NOT NULL DEFAULT 0,
            image_height INTEGER NOT NULL DEFAULT 0,
            sample_type TEXT NOT NULL DEFAULT 'NG',
            dataset_status TEXT NOT NULL DEFAULT 'VERIFIED',
            camera_angle TEXT NOT NULL DEFAULT 'Front',
            roi_bbox_json TEXT NOT NULL DEFAULT '[]',
            ai_pre_annotations_json TEXT NOT NULL DEFAULT '[]',
            source_inspection_code TEXT NOT NULL DEFAULT '',
            is_primary INTEGER NOT NULL DEFAULT 0,
            annotations_json TEXT NOT NULL DEFAULT '[]',
            notes TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS model_versions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_id TEXT NOT NULL UNIQUE,
            product_id TEXT NOT NULL DEFAULT 'GENERAL',
            product_category TEXT NOT NULL DEFAULT 'GENERAL',
            model_type TEXT NOT NULL DEFAULT 'patchcore',
            version TEXT NOT NULL,
            dataset_version TEXT NOT NULL DEFAULT 'ds-1',
            artifact_path TEXT NOT NULL DEFAULT '',
            training_params_json TEXT NOT NULL DEFAULT '{}',
            validation_metrics_json TEXT NOT NULL DEFAULT '{}',
            approval_status TEXT NOT NULL DEFAULT 'CANDIDATE',
            is_active INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        );
        """
    )

    # Safe schema migrations for existing SQLite databases
    def _ensure_col(table: str, col: str, ddl: str) -> None:
        existing_cols = {r["name"] for r in cur.execute(f"PRAGMA table_info({table})").fetchall()}
        if col not in existing_cols:
            cur.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}")

    _ensure_col("products", "product_category", "TEXT NOT NULL DEFAULT 'GENERAL'")
    _ensure_col("products", "critical_zones_json", "TEXT NOT NULL DEFAULT '[]'")
    _ensure_col("products", "defect_criteria_json", "TEXT NOT NULL DEFAULT '[]'")
    _ensure_col("products", "calibration_json", "TEXT NOT NULL DEFAULT '{}'")
    _ensure_col("products", "active_models_json", "TEXT NOT NULL DEFAULT '{}'")
    _ensure_col("inspection_records", "camera_angle", "TEXT NOT NULL DEFAULT 'Front'")
    _ensure_col("training_samples", "dataset_status", "TEXT NOT NULL DEFAULT 'VERIFIED'")
    _ensure_col("training_samples", "camera_angle", "TEXT NOT NULL DEFAULT 'Front'")
    _ensure_col("training_samples", "roi_bbox_json", "TEXT NOT NULL DEFAULT '[]'")
    _ensure_col("training_samples", "ai_pre_annotations_json", "TEXT NOT NULL DEFAULT '[]'")
    _ensure_col("training_samples", "source_inspection_code", "TEXT NOT NULL DEFAULT ''")
    _ensure_col("training_samples", "is_primary", "INTEGER NOT NULL DEFAULT 0")

    now = utc_now_iso()
    for key, val in DEFAULT_SETTINGS.items():
        cur.execute(
            """
            INSERT OR IGNORE INTO system_settings (setting_key, setting_value, updated_at)
            VALUES (?, ?, ?)
            """,
            (key, val, now),
        )

    for key, val, desc in DEFAULT_RULES:
        cur.execute(
            """
            INSERT OR IGNORE INTO inspection_rules (rule_key, rule_value, description, updated_at)
            VALUES (?, ?, ?, ?)
            """,
            (key, val, desc, now),
        )

    conn.commit()
    conn.close()


def get_all_settings() -> dict:
    conn = get_connection()
    rows = conn.execute("SELECT setting_key, setting_value FROM system_settings").fetchall()
    conn.close()
    result = dict(DEFAULT_SETTINGS)
    for row in rows:
        result[row["setting_key"]] = row["setting_value"]
    return result


def get_all_rules() -> dict:
    conn = get_connection()
    rows = conn.execute("SELECT rule_key, rule_value, description FROM inspection_rules").fetchall()
    conn.close()
    return {
        row["rule_key"]: {"value": row["rule_value"], "description": row["description"]}
        for row in rows
    }
