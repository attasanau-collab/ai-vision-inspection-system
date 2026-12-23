"""
Supabase Cloud Sync Service (REST API via httpx).
Syncs products, inspection records, and system settings to the user's Supabase project
using the configured Project URL and Publishable Key.
Fails gracefully offline so local SQLite inspection never breaks.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import httpx

from backend.database import get_all_settings

logger = logging.getLogger(__name__)


class SupabaseSyncService:
    def _config(self) -> Tuple[bool, str, str]:
        settings = get_all_settings()
        enabled = str(settings.get("supabase_sync_enabled", "true")).lower() == "true"
        url = str(settings.get("supabase_url", "")).strip().rstrip("/")
        key = str(settings.get("supabase_publishable_key", "")).strip()
        return (enabled and bool(url) and bool(key)), url, key

    def _headers(self, key: str) -> Dict[str, str]:
        return {
            "apikey": key,
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Prefer": "resolution=merge-duplicates,return=minimal",
        }

    def check_connection(self) -> Dict[str, Any]:
        enabled, url, key = self._config()
        if not enabled:
            return {"connected": False, "configured": False, "message": "Supabase sync disabled or not configured"}
        try:
            with httpx.Client(timeout=4.0) as client:
                r = client.get(
                    f"{url}/rest/v1/inspection_records?select=id&limit=1",
                    headers={"apikey": key, "Authorization": f"Bearer {key}"},
                )
            if r.status_code == 200:
                return {"connected": True, "configured": True, "tables_ready": True, "message": "Supabase connected & tables ready"}
            if r.status_code in (404, 400):
                return {
                    "connected": True,
                    "configured": True,
                    "tables_ready": False,
                    "message": "Supabase reachable — please run supabase/schema.sql in Supabase SQL Editor to create tables",
                }
            return {
                "connected": False,
                "configured": True,
                "tables_ready": False,
                "message": f"Supabase HTTP {r.status_code}: {r.text[:120]}",
            }
        except Exception as exc:
            return {"connected": False, "configured": True, "tables_ready": False, "message": str(exc)}

    def sync_inspection(self, record: Dict[str, Any]) -> bool:
        enabled, url, key = self._config()
        if not enabled:
            return False
        payload = {
            "inspection_code": record.get("inspection_code"),
            "product_id": record.get("product_id", ""),
            "part_number": record.get("part_number", ""),
            "product_name": record.get("product_name", ""),
            "material": record.get("material", ""),
            "work_order": record.get("work_order", ""),
            "original_image_url": record.get("original_image_url", ""),
            "annotated_image_url": record.get("annotated_image_url", ""),
            "decision": record.get("decision", "REVIEW"),
            "decision_reason": record.get("decision_reason", ""),
            "model_used": record.get("model_used", ""),
            "model_ready": bool(record.get("model_ready", False)),
            "defect_count": int(record.get("defect_count", 0)),
            "ok_region_count": int(record.get("ok_region_count", 0)),
            "avg_confidence": float(record.get("avg_confidence", 0.0)),
            "opencv_summary": record.get("opencv_analysis", {}),
            "detections": record.get("detections", []),
            "measurement": record.get("measurement", {}),
            "verifications": record.get("verifications", []),
            "processing_time_ms": float(record.get("processing_time_ms", 0.0)),
            "defect_only_mode": bool(record.get("defect_only_mode", True)),
            "created_at": record.get("created_at"),
        }
        try:
            with httpx.Client(timeout=5.0) as client:
                r = client.post(
                    f"{url}/rest/v1/inspection_records?on_conflict=inspection_code",
                    headers=self._headers(key),
                    json=payload,
                )
            return r.status_code in (200, 201, 204)
        except Exception as exc:
            logger.debug("Supabase inspection sync skipped: %s", exc)
            return False

    def sync_product(self, product: Dict[str, Any]) -> bool:
        enabled, url, key = self._config()
        if not enabled:
            return False
        payload = {
            "product_id": product.get("product_id"),
            "part_number": product.get("part_number", ""),
            "product_name": product.get("product_name", ""),
            "material": product.get("material", ""),
            "work_order": product.get("work_order", ""),
            "standard_width_mm": product.get("standard_width_mm"),
            "standard_height_mm": product.get("standard_height_mm"),
            "tolerance_mm": product.get("tolerance_mm", 2.0),
            "pixels_per_mm": product.get("pixels_per_mm", 0.0),
            "defect_only_mode": bool(product.get("defect_only_mode", True)),
            "notes": product.get("notes", ""),
            "created_at": product.get("created_at"),
            "updated_at": product.get("updated_at"),
        }
        try:
            with httpx.Client(timeout=5.0) as client:
                r = client.post(
                    f"{url}/rest/v1/products?on_conflict=product_id",
                    headers=self._headers(key),
                    json=payload,
                )
            return r.status_code in (200, 201, 204)
        except Exception as exc:
            logger.debug("Supabase product sync skipped: %s", exc)
            return False


supabase_sync = SupabaseSyncService()
