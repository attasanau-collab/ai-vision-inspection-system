"""
10-Image Custom QC Model Training Service.
Trains BOTH:
  1. Scale-Invariant OpenCV Reference + Patch Feature Profile (weights/reference_profile.json)
     -> Instant (<2s), works reliably with 10 photos even when phone camera distance varies!
  2. Real Ultralytics YOLO Multi-Scale Augmented Model (weights/best.pt)
     -> Augments the 10+ annotated images across multiple scales (0.7x - 1.3x), lighting, and flips
        to specifically handle near/far handheld phone photography, then fine-tunes YOLO and saves weights/best.pt.
"""

from __future__ import annotations

import json
import logging
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from backend.database import (
    TRAINING_DIR,
    WEIGHTS_DIR,
    get_connection,
    utc_now_iso,
)
from .opencv_processor import REFERENCE_PROFILE_PATH, opencv_processor
from .patchcore_detector import patchcore_detector
from .yolo_detector import yolo_detector

logger = logging.getLogger(__name__)


class TrainingService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state: Dict[str, Any] = {
            "status": "idle",  # idle | running | completed | completed_reference_only | failed
            "progress": 0,
            "stage": "",
            "message": "พร้อมสำหรับเทรนโมเดล (แนะนำอย่างน้อย 10 ภาพ)",
            "started_at": None,
            "finished_at": None,
            "sample_count": 0,
            "yolo_trained": False,
            "reference_trained": False,
            "classes": [],
            "metrics": {},
        }

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            state = dict(self._state)
        conn = get_connection()
        row = conn.execute("SELECT COUNT(*) AS cnt FROM training_samples").fetchone()
        ok_row = conn.execute("SELECT COUNT(*) AS cnt FROM training_samples WHERE UPPER(sample_type) = 'OK'").fetchone()
        conn.close()
        state["sample_count"] = int(row["cnt"]) if row else 0
        state["ok_sample_count"] = int(ok_row["cnt"]) if ok_row else 0
        pc_ready, _ = patchcore_detector.is_ready()
        yolo_ready, _ = yolo_detector.is_model_ready("best.pt")
        ref_ready, _ = opencv_processor.has_reference_profile()
        state["patchcore_ready"] = pc_ready
        state["backbone"] = patchcore_detector.backbone
        state["anomalib_version"] = patchcore_detector.anomalib_version
        state["yolo_ready"] = yolo_ready
        state["reference_ready"] = ref_ready
        return state

    def _update(self, **kwargs: Any) -> None:
        with self._lock:
            self._state.update(kwargs)

    def start_training(
        self,
        product_id: str = "GENERAL",
        epochs: int = 25,
        run_yolo: bool = True,
        min_images: int = 10,
    ) -> Dict[str, Any]:
        with self._lock:
            if self._state["status"] == "running":
                return {"started": False, "message": "กำลังเทรนโมเดลอยู่ในขณะนี้ กรุณารอสักครู่", "state": dict(self._state)}

        conn = get_connection()
        # STRICT: Only use human-VERIFIED Ground Truth samples (exclude PENDING_REVIEW feedback!)
        if product_id and product_id != "ALL":
            rows = conn.execute(
                "SELECT * FROM training_samples WHERE (product_id = ? OR product_id = 'GENERAL') AND COALESCE(dataset_status, 'VERIFIED') = 'VERIFIED' ORDER BY id ASC",
                (product_id,),
            ).fetchall()
            if len(rows) == 0:
                rows = conn.execute("SELECT * FROM training_samples WHERE COALESCE(dataset_status, 'VERIFIED') = 'VERIFIED' ORDER BY id ASC").fetchall()
        else:
            rows = conn.execute("SELECT * FROM training_samples WHERE COALESCE(dataset_status, 'VERIFIED') = 'VERIFIED' ORDER BY id ASC").fetchall()
        conn.close()

        samples = [dict(r) for r in rows]
        ok_samples = [s for s in samples if str(s.get("sample_type", "")).upper() == "OK"]
        if len(ok_samples) < 2:
            return {
                "started": False,
                "message": f"ต้องมีภาพสินค้าปกติ (OK) อย่างน้อย 2 ภาพสำหรับเทรน PatchCore (wide_resnet50_2) ปัจจุบันมี {len(ok_samples)} ภาพ",
                "sample_count": len(samples),
            }

        self._update(
            status="running",
            progress=5,
            stage="Preparing PatchCore (wide_resnet50_2)",
            message=f"เริ่มต้นเทรน PatchCore (wide_resnet50_2 บน Anomalib) จากภาพ OK {len(ok_samples)} ภาพ / NG {len(samples) - len(ok_samples)} ภาพ...",
            started_at=utc_now_iso(),
            finished_at=None,
            sample_count=len(samples),
            patchcore_trained=False,
            yolo_trained=False,
            reference_trained=False,
            metrics={},
        )

        worker = threading.Thread(
            target=self._run_training_pipeline,
            args=(samples, product_id or "GENERAL", epochs, run_yolo),
            daemon=True,
        )
        worker.start()

        return {
            "started": True,
            "message": f"เริ่มเทรน PatchCore (wide_resnet50_2) จาก {len(samples)} ภาพแล้ว",
            "state": self.get_status(),
        }

    def _run_training_pipeline(
        self,
        samples: List[Dict[str, Any]],
        product_id: str,
        epochs: int,
        run_yolo: bool,
    ) -> None:
        try:
            t0 = time.time()
            ok_paths = [s["image_path"] for s in samples if str(s.get("sample_type", "")).upper() == "OK"]
            ng_paths = [s["image_path"] for s in samples if str(s.get("sample_type", "")).upper() != "OK"]

            # --------------------------------------------------------------
            # STAGE 1 (PRIMARY): Train Anomalib PatchCore (wide_resnet50_2)
            # Zero manual bounding-box drawing required!
            # --------------------------------------------------------------
            def _pc_progress(pct: int, msg: str):
                self._update(
                    progress=min(85, pct),
                    stage="Training PatchCore (wide_resnet50_2 · anomalib)",
                    message=msg,
                )

            # Determine next version & whether an active APPROVED model already exists for this product
            pid_clean = (product_id or "GENERAL").strip() or "GENERAL"
            safe_pid = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in pid_clean)
            conn_v = get_connection()
            existing_vers = conn_v.execute(
                "SELECT * FROM model_versions WHERE product_id = ? AND model_type = 'patchcore' ORDER BY id DESC",
                (pid_clean,),
            ).fetchall()
            has_approved = any(bool(r["is_active"]) and r["approval_status"] == "APPROVED" for r in existing_vers)
            next_num = len(existing_vers) + 1
            ver_tag = f"v{next_num}.0"
            model_id = f"patchcore_{safe_pid}_{ver_tag}"
            ds_version = f"ds-{len(samples)}-{int(time.time()) % 10000}"
            artifact_file = WEIGHTS_DIR / f"patchcore_{safe_pid}_{ver_tag}.pt"
            conn_v.close()

            pc_meta = patchcore_detector.train(
                ok_image_paths=ok_paths,
                ng_image_paths=ng_paths,
                progress_cb=_pc_progress,
                product_id=pid_clean,
                save_path=artifact_file if has_approved else None,
            )
            # If first model (no approved active yet), also copy to versioned artifact_file for rollback history
            if not has_approved and Path(pc_meta.get("artifact_path", "")).exists():
                shutil.copy2(pc_meta["artifact_path"], str(artifact_file))

            # Register in model_versions: CANDIDATE if an active model already exists (never auto-overwrite!)
            conn_r = get_connection()
            conn_r.execute(
                """
                INSERT OR REPLACE INTO model_versions (
                    model_id, product_id, product_category, model_type, version,
                    dataset_version, artifact_path, training_params_json, validation_metrics_json,
                    approval_status, is_active, created_at
                ) VALUES (?, ?, 'GENERAL', 'patchcore', ?, ?, ?, ?, '{}', ?, ?, ?)
                """,
                (
                    model_id,
                    pid_clean,
                    ver_tag,
                    ds_version,
                    str(artifact_file),
                    json.dumps({"backbone": patchcore_detector.backbone, "ok_samples": len(ok_paths), "ng_samples": len(ng_paths)}),
                    "CANDIDATE" if has_approved else "APPROVED",
                    0 if has_approved else 1,
                    utc_now_iso(),
                ),
            )
            conn_r.commit()
            conn_r.close()
            self._update(
                progress=88,
                patchcore_trained=True,
                stage=f"PatchCore {ver_tag} ({'CANDIDATE - รอ Approve' if has_approved else 'APPROVED'})",
                message=f"เทรน PatchCore {ver_tag} ({pid_clean}) สำเร็จ! {'บันทึกเป็น CANDIDATE (ยังไม่ทับโมเดลใช้งานจริงจนกว่าจะ Approve)' if has_approved else 'เปิดใช้งานเป็นโมเดลหลักแล้ว'}",
            )

            # Optional secondary YOLO fine-tuning ONLY if user manually drew boxes & opted in
            annotated_samples = [
                s for s in samples if len(json.loads(s.get("annotations_json") or "[]")) > 0
            ]
            yolo_ok = False
            yolo_metrics: Dict[str, Any] = {}
            if run_yolo and len(annotated_samples) >= 4:
                self._update(
                    progress=90,
                    stage="Optional YOLO Fine-Tuning",
                    message="กำลังเทรน YOLO เสริมจากกรอบที่วาดไว้...",
                )
                dataset_yaml, class_names, _ = self._prepare_yolo_dataset(annotated_samples)
                yolo_ok, _, yolo_metrics = self._train_yolo(dataset_yaml, epochs=epochs)
                if yolo_ok:
                    yolo_detector.invalidate_cache()

            elapsed = round(time.time() - t0, 1)
            self._update(
                status="completed",
                progress=100,
                stage="Completed (PatchCore wide_resnet50_2 Ready)",
                message=f"เทรน PatchCore (wide_resnet50_2 บน Anomalib) สำเร็จพร้อมใช้งานจริง ({elapsed}s)",
                finished_at=utc_now_iso(),
                patchcore_trained=True,
                yolo_trained=yolo_ok,
                metrics={
                    "elapsed_sec": elapsed,
                    **pc_meta,
                    **yolo_metrics,
                },
            )
        except Exception as exc:
            logger.exception("Training pipeline error")
            self._update(
                status="failed",
                progress=0,
                stage="Failed",
                message=f"เกิดข้อผิดพลาดระหว่างการเทรน PatchCore: {exc}",
                finished_at=utc_now_iso(),
            )

    def _build_reference_profile(self, samples: List[Dict[str, Any]], product_id: str) -> Dict[str, Any]:
        ok_templates = []
        ok_prototypes = []
        defect_prototypes = []
        class_set = set()

        for s in samples:
            img_path = Path(s["image_path"])
            if not img_path.exists():
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            annos = json.loads(s.get("annotations_json") or "[]")
            sample_type = str(s.get("sample_type", "NG")).upper()

            sample_ok_boxes = []
            for a in annos:
                bbox = self._resolve_pixel_bbox(a, w, h)
                if bbox is None:
                    continue
                x1, y1, x2, y2 = bbox
                patch = img[y1:y2, x1:x2]
                if patch.size == 0:
                    continue
                feat = opencv_processor.compute_patch_feature(patch)
                status_tag = str(a.get("status_tag", "NOK")).upper()
                label = str(a.get("class_name", "OK" if status_tag == "OK" else "Surface Defect")).strip()
                class_set.add(label)

                if status_tag == "OK" or label.lower() == "ok":
                    ok_prototypes.append({"label": label or "OK", "feature": feat})
                    sample_ok_boxes.append({"bbox": [x1, y1, x2, y2], "label": label or "OK"})
                else:
                    defect_prototypes.append({"label": label, "feature": feat})

            if sample_type == "OK" or (len(sample_ok_boxes) > 0 and all(str(a.get("status_tag", "OK")).upper() == "OK" for a in annos)):
                ok_templates.append({
                    "sample_id": s["id"],
                    "image_path": str(img_path),
                    "width": w,
                    "height": h,
                    "ok_boxes": sample_ok_boxes,
                })
                # Also extract global OK feature if no explicit OK box drawn
                if not sample_ok_boxes:
                    ok_prototypes.append({
                        "label": "OK",
                        "feature": opencv_processor.compute_patch_feature(img),
                    })

        # Load existing profiles file and update target product profile
        existing: Dict[str, Any] = {"profiles": {}}
        if REFERENCE_PROFILE_PATH.exists():
            try:
                existing = json.loads(REFERENCE_PROFILE_PATH.read_text(encoding="utf-8"))
            except Exception:
                existing = {"profiles": {}}

        profile_entry = {
            "product_id": product_id,
            "updated_at": utc_now_iso(),
            "sample_count": len(samples),
            "classes": sorted(class_set),
            "ok_templates": ok_templates,
            "ok_prototypes": ok_prototypes,
            "defect_prototypes": defect_prototypes,
        }
        existing.setdefault("profiles", {})[product_id] = profile_entry
        if product_id != "GENERAL" and "GENERAL" not in existing["profiles"]:
            existing["profiles"]["GENERAL"] = profile_entry

        REFERENCE_PROFILE_PATH.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")

        return {
            "classes": sorted(class_set),
            "ok_templates": len(ok_templates),
            "ok_patches": len(ok_prototypes),
            "defect_patches": len(defect_prototypes),
        }

    def _prepare_yolo_dataset(self, samples: List[Dict[str, Any]]):
        ds_dir = TRAINING_DIR / "yolo_dataset"
        if ds_dir.exists():
            shutil.rmtree(ds_dir, ignore_errors=True)
        for sub in ("images/train", "images/val", "labels/train", "labels/val"):
            (ds_dir / sub).mkdir(parents=True, exist_ok=True)

        # Build class list preserving OK + defect classes
        class_names: List[str] = []
        for s in samples:
            for a in json.loads(s.get("annotations_json") or "[]"):
                status_tag = str(a.get("status_tag", "NOK")).upper()
                cname = str(a.get("class_name", "OK" if status_tag == "OK" else "Surface Defect")).strip()
                if status_tag == "OK" and not cname.lower().startswith("ok"):
                    cname = f"OK_{cname}" if cname else "OK"
                if cname not in class_names:
                    class_names.append(cname)

        if not class_names:
            class_names = ["OK", "Surface Defect"]
        class_to_id = {c: idx for idx, c in enumerate(class_names)}

        total_written = 0
        for idx, s in enumerate(samples):
            img_path = Path(s["image_path"])
            if not img_path.exists():
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            annos = json.loads(s.get("annotations_json") or "[]")
            boxes = []
            for a in annos:
                bbox = self._resolve_pixel_bbox(a, w, h)
                if bbox is None:
                    continue
                status_tag = str(a.get("status_tag", "NOK")).upper()
                cname = str(a.get("class_name", "OK" if status_tag == "OK" else "Surface Defect")).strip()
                if status_tag == "OK" and not cname.lower().startswith("ok"):
                    cname = f"OK_{cname}" if cname else "OK"
                boxes.append((class_to_id[cname], bbox))

            if not boxes:
                continue

            # Split ~80% train / ~20% val (at least 1 val)
            is_val = (idx % 5 == 0)
            split = "val" if is_val else "train"

            # Always write original
            self._write_yolo_sample(ds_dir, split, f"s{s['id']}_orig", img, boxes)
            total_written += 1

            # Also write into train with multi-scale + lighting + flip augmentations
            # so mobile photos taken closer/farther work accurately!
            aug_variants = self._augment_multiscale(img, boxes)
            for aug_name, aug_img, aug_boxes in aug_variants:
                self._write_yolo_sample(ds_dir, "train", f"s{s['id']}_{aug_name}", aug_img, aug_boxes)
                total_written += 1

        yaml_content = (
            f"path: {ds_dir.as_posix()}\n"
            f"train: images/train\n"
            f"val: images/val\n"
            f"names:\n"
            + "".join(f"  {i}: {name}\n" for i, name in enumerate(class_names))
        )
        yaml_path = ds_dir / "dataset.yaml"
        yaml_path.write_text(yaml_content, encoding="utf-8")
        return yaml_path, class_names, total_written

    @staticmethod
    def _augment_multiscale(img: np.ndarray, boxes: List[tuple]):
        """Generate multi-scale (near/far simulation), horizontal flip, and brightness variants."""
        h, w = img.shape[:2]
        variants = []

        # 1. Horizontal Flip
        flipped = cv2.flip(img, 1)
        f_boxes = [(cid, [w - b[2], b[1], w - b[0], b[3]]) for cid, b in boxes]
        variants.append(("hflip", flipped, f_boxes))

        # 2. Zoom-Out / Far Phone Simulation (scale 0.72 centered on canvas)
        for scale_label, sc in (("far72", 0.72), ("far85", 0.85)):
            nh, nw = max(32, int(h * sc)), max(32, int(w * sc))
            resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
            bg_val = int(np.median(img))
            canvas = np.full((h, w, 3), bg_val, dtype=np.uint8)
            ox, oy = (w - nw) // 2, (h - nh) // 2
            canvas[oy : oy + nh, ox : ox + nw] = resized
            s_boxes = [
                (cid, [int(b[0] * sc + ox), int(b[1] * sc + oy), int(b[2] * sc + ox), int(b[3] * sc + oy)])
                for cid, b in boxes
            ]
            variants.append((scale_label, canvas, s_boxes))

        # 3. Zoom-In / Close Phone Simulation (crop 82% around center if all boxes stay valid)
        cx1, cy1 = int(w * 0.09), int(h * 0.09)
        cx2, cy2 = int(w * 0.91), int(h * 0.91)
        cw, ch = cx2 - cx1, cy2 - cy1
        cropped = cv2.resize(img[cy1:cy2, cx1:cx2], (w, h), interpolation=cv2.INTER_LINEAR)
        sx, sy = w / float(cw), h / float(ch)
        c_boxes = []
        for cid, b in boxes:
            nx1 = int(np.clip((b[0] - cx1) * sx, 0, w - 1))
            ny1 = int(np.clip((b[1] - cy1) * sy, 0, h - 1))
            nx2 = int(np.clip((b[2] - cx1) * sx, 0, w - 1))
            ny2 = int(np.clip((b[3] - cy1) * sy, 0, h - 1))
            if (nx2 - nx1) >= 8 and (ny2 - ny1) >= 8:
                c_boxes.append((cid, [nx1, ny1, nx2, ny2]))
        if c_boxes:
            variants.append(("near122", cropped, c_boxes))

        # 4. Brightness/Contrast Shift (factory lighting variations)
        bright = cv2.convertScaleAbs(img, alpha=1.12, beta=14)
        dark = cv2.convertScaleAbs(img, alpha=0.88, beta=-12)
        variants.append(("bright", bright, boxes))
        variants.append(("dark", dark, boxes))

        return variants

    @staticmethod
    def _write_yolo_sample(ds_dir: Path, split: str, stem: str, img: np.ndarray, boxes: List[tuple]) -> None:
        h, w = img.shape[:2]
        img_out = ds_dir / "images" / split / f"{stem}.jpg"
        lbl_out = ds_dir / "labels" / split / f"{stem}.txt"
        cv2.imwrite(str(img_out), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

        lines = []
        for cid, (x1, y1, x2, y2) in boxes:
            xc = np.clip(((x1 + x2) / 2.0) / float(w), 0.0, 1.0)
            yc = np.clip(((y1 + y2) / 2.0) / float(h), 0.0, 1.0)
            bw = np.clip((x2 - x1) / float(w), 0.005, 1.0)
            bh = np.clip((y2 - y1) / float(h), 0.005, 1.0)
            lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        lbl_out.write_text("\n".join(lines), encoding="utf-8")

    def _train_yolo(self, dataset_yaml: Path, epochs: int = 25):
        try:
            from ultralytics import YOLO
        except Exception as exc:
            return False, f"Ultralytics not installed: {exc}", {}

        # Choose base weight: local pretrained if available, else download yolo11n.pt or yolov8n.pt
        base_weight = None
        for cand in ("yolo11n.pt", "yolov8n.pt"):
            if (WEIGHTS_DIR / cand).exists():
                base_weight = str(WEIGHTS_DIR / cand)
                break
        if base_weight is None:
            base_weight = "yolo11n.pt"

        try:
            model = YOLO(base_weight)
            project_dir = TRAINING_DIR / "runs"

            def _on_epoch_end(trainer):
                ep = int(getattr(trainer, "epoch", 0)) + 1
                tot = max(1, int(getattr(trainer, "epochs", epochs)))
                pct = 55 + int((ep / float(tot)) * 40)
                self._update(
                    progress=min(95, pct),
                    stage=f"Training YOLO Epoch {ep}/{tot}",
                    message=f"กำลังเทรน YOLO รอบที่ {ep}/{tot}...",
                )

            model.add_callback("on_fit_epoch_end", _on_epoch_end)

            results = model.train(
                data=str(dataset_yaml),
                epochs=max(5, min(epochs, 100)),
                imgsz=416,
                batch=4,
                patience=10,
                project=str(project_dir),
                name="qc_custom",
                exist_ok=True,
                verbose=False,
                plots=False,
                workers=0,
            )

            best_src = project_dir / "qc_custom" / "weights" / "best.pt"
            if not best_src.exists():
                best_src = project_dir / "qc_custom" / "weights" / "last.pt"
            if best_src.exists():
                shutil.copy2(str(best_src), str(WEIGHTS_DIR / "best.pt"))
                metrics = {}
                if hasattr(results, "results_dict") and isinstance(results.results_dict, dict):
                    for k, v in results.results_dict.items():
                        try:
                            metrics[str(k)] = round(float(v), 4)
                        except Exception:
                            pass
                return True, "YOLO weights saved to weights/best.pt", metrics
            return False, "Training finished but best.pt was not generated.", {}
        except Exception as exc:
            logger.warning("YOLO fine-tuning failed: %s", exc)
            return False, str(exc), {}

    @staticmethod
    def _resolve_pixel_bbox(anno: Dict[str, Any], w: int, h: int) -> Optional[List[int]]:
        bbox = anno.get("bbox")
        if not bbox or len(bbox) != 4:
            return None
        x1, y1, x2, y2 = [float(v) for v in bbox]
        # Normalized 0..1 coordinates support
        if max(x1, y1, x2, y2) <= 1.05:
            x1, x2 = x1 * w, x2 * w
            y1, y2 = y1 * h, y2 * h
        x1_i = int(np.clip(min(x1, x2), 0, w - 1))
        y1_i = int(np.clip(min(y1, y2), 0, h - 1))
        x2_i = int(np.clip(max(x1, x2), 0, w - 1))
        y2_i = int(np.clip(max(y1, y2), 0, h - 1))
        if (x2_i - x1_i) < 6 or (y2_i - y1_i) < 6:
            return None
        return [x1_i, y1_i, x2_i, y2_i]


training_service = TrainingService()
