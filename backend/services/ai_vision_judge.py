"""
AI Vision Judge & Advisory Service (Python Backend Adapter).
Supports Server Environment Keys ONLY:
  1) OPENAI_API_KEY (gpt-4o-mini)
  2) GROQ_API_KEY (meta-llama/llama-4-scout-17b-16e-instruct)
  3) GEMINI_API_KEY (gemini-2.5-flash)
Normalizes defects through Shared Defect Taxonomy and outputs normalized `proposed_bbox`
explicitly tagged `source: "ai_vision_proposal"` (strictly separated from YOLO detections!).
"""

from __future__ import annotations

import base64
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import httpx
import numpy as np

from .defect_taxonomy import DEFAULT_CLASS_CODES, normalize_defect_code

logger = logging.getLogger(__name__)

OPENAI_MODEL = "gpt-4o-mini"
GROQ_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"
GEMINI_MODEL = "gemini-2.5-flash"


def _clamp_bbox(arr: Any) -> Optional[List[float]]:
    if not isinstance(arr, (list, tuple)) or len(arr) != 4:
        return None
    try:
        x1, y1, x2, y2 = [float(v) for v in arr]
    except Exception:
        return None
    mx = max(x1, y1, x2, y2)
    if mx > 1.05:
        div = 100.0 if mx <= 100.5 else 1000.0
        x1, y1, x2, y2 = x1 / div, y1 / div, x2 / div, y2 / div
    nx1 = max(0.0, min(0.98, min(x1, x2)))
    ny1 = max(0.0, min(0.98, min(y1, y2)))
    nx2 = max(nx1 + 0.02, min(1.0, max(x1, x2)))
    ny2 = max(ny1 + 0.02, min(1.0, max(y1, y2)))
    return [round(nx1, 4), round(ny1, 4), round(nx2, 4), round(ny2, 4)]


def _encode_bgr_to_data_url(image_bgr: np.ndarray, max_dim: int = 768, quality: int = 82) -> tuple[str, str]:
    h, w = image_bgr.shape[:2]
    scale = min(1.0, float(max_dim) / float(max(1, max(h, w))))
    if scale < 1.0:
        image_bgr = cv2.resize(image_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return "", ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}", b64


def _encode_path_to_data_url(path: Path, max_dim: int = 640) -> tuple[str, str]:
    if not path.exists():
        return "", ""
    img = cv2.imread(str(path))
    if img is None:
        return "", ""
    return _encode_bgr_to_data_url(img, max_dim=max_dim, quality=78)


def _sanitize_judge(raw: Dict[str, Any], provider: str, model_name: str) -> Dict[str, Any]:
    assessment = str(raw.get("assessment", "UNCERTAIN")).strip().upper()
    if assessment == "NG":
        assessment = "NOK"
    if assessment not in ("OK", "NOK", "UNCERTAIN"):
        assessment = "UNCERTAIN"

    try:
        confidence = float(raw.get("confidence", 0.0))
    except Exception:
        confidence = 0.0
    confidence = round(max(0.0, min(1.0, confidence)), 4)

    completeness = str(raw.get("completeness", "UNKNOWN")).strip().upper()
    if completeness not in ("COMPLETE", "INCOMPLETE", "UNKNOWN"):
        completeness = "UNKNOWN"

    image_quality = str(raw.get("image_quality", "FAIR")).strip().upper()
    if image_quality not in ("GOOD", "FAIR", "POOR"):
        image_quality = "FAIR"

    defects = []
    for d in raw.get("defects") or []:
        if isinstance(d, dict) and (d.get("type") or d.get("description")):
            sev = str(d.get("severity", "MEDIUM")).upper()
            defects.append({
                "type": normalize_defect_code(str(d.get("type", "OTHER_DEFECT"))),
                "severity": sev if sev in ("LOW", "MEDIUM", "HIGH") else "MEDIUM",
                "description": str(d.get("description", "")).strip(),
                "location_description": str(d.get("location_description", "บนตัวชิ้นงาน")).strip(),
                "proposed_bbox": _clamp_bbox(d.get("proposed_bbox") or d.get("bbox")),
                "source": "ai_vision_proposal",
            })

    evidence = [str(e).strip() for e in (raw.get("evidence") or []) if str(e).strip()]
    uncertainties = [str(u).strip() for u in (raw.get("uncertainties") or []) if str(u).strip()]

    if assessment == "NOK" and not defects and completeness != "INCOMPLETE":
        assessment = "UNCERTAIN"
        uncertainties.append("AI Vision ระบุ NOK โดยไม่มีหลักฐานตำหนิชัดเจน")
    if image_quality == "POOR" and assessment == "OK":
        assessment = "UNCERTAIN"
        confidence = min(confidence, 0.4)
        uncertainties.append("คุณภาพภาพต่ำ (POOR)")
    if assessment == "UNCERTAIN":
        confidence = min(confidence, 0.5)

    reasoning = str(raw.get("reasoning_summary", "")).strip() or (
        "ชิ้นงานมีลักษณะสมบูรณ์ ไม่พบตำหนิที่มองเห็นได้"
        if assessment == "OK"
        else "พบความผิดปกติหรือความไม่สมบูรณ์บนชิ้นงาน"
        if assessment == "NOK"
        else "ไม่สามารถประเมินได้อย่างมั่นใจจากภาพนี้"
    )

    return {
        "available": True,
        "status": "AVAILABLE",
        "source": "ai_vision_proposal",
        "provider": provider,
        "model": model_name,
        "assessment": assessment,
        "confidence": confidence,
        "product_identified": bool(raw.get("product_identified", assessment != "UNCERTAIN")),
        "product_type": str(raw.get("product_type", "")).strip(),
        "defects": defects,
        "completeness": completeness,
        "image_quality": image_quality,
        "reasoning_summary": reasoning,
        "evidence": evidence,
        "uncertainties": uncertainties,
        "advisory_summary_th": str(raw.get("advisory_summary_th") or reasoning).strip(),
        "is_decision_maker": False,
    }


class AIVisionJudgeService:
    def get_status(self) -> Dict[str, Any]:
        openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
        groq_key = os.environ.get("GROQ_API_KEY", "").strip()
        gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
        return {
            "configured": bool(openai_key or groq_key or gemini_key),
            "openai_configured": bool(openai_key),
            "groq_configured": bool(groq_key),
            "gemini_configured": bool(gemini_key),
            "model": OPENAI_MODEL if openai_key else (GROQ_MODEL if groq_key else (GEMINI_MODEL if gemini_key else "NOT_CONFIGURED")),
        }

    def judge(
        self,
        original_bgr: np.ndarray,
        preprocessed_bgr: Optional[np.ndarray] = None,
        reference_ok_paths: Optional[List[str]] = None,
        reference_ng_paths: Optional[List[str]] = None,
        product_info: Optional[Dict[str, Any]] = None,
        product_standard: Optional[Dict[str, Any]] = None,
        defect_criteria: Optional[List[str]] = None,
        camera_angle: str = "Front",
        cv_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
        groq_key = os.environ.get("GROQ_API_KEY", "").strip()
        gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not openai_key and not groq_key and not gemini_key:
            return {
                "available": False,
                "status": "NOT_CONFIGURED",
                "source": "ai_vision_proposal",
                "provider": "none",
                "model": "NOT_CONFIGURED",
                "assessment": "UNCERTAIN",
                "confidence": 0.0,
                "product_identified": False,
                "product_type": "",
                "defects": [],
                "completeness": "UNKNOWN",
                "image_quality": "FAIR",
                "reasoning_summary": "ยังไม่ได้ตั้งค่า OPENAI_API_KEY / GROQ_API_KEY / GEMINI_API_KEY ฝั่งเซิร์ฟเวอร์",
                "evidence": [],
                "uncertainties": ["AI Vision Judge ยังไม่ได้เชื่อมต่อ API Key"],
                "advisory_summary_th": "",
                "is_decision_maker": False,
            }

        orig_url, orig_b64 = _encode_bgr_to_data_url(original_bgr, max_dim=768)
        if not orig_url:
            return self._error_result("Failed to encode image")

        data_urls = [orig_url]
        b64_list = [orig_b64]
        has_prep = False
        if preprocessed_bgr is not None and preprocessed_bgr.size > 0:
            p_url, p_b64 = _encode_bgr_to_data_url(preprocessed_bgr, max_dim=512)
            if p_url:
                data_urls.append(p_url)
                b64_list.append(p_b64)
                has_prep = True

        ref_ok_cnt = 0
        for p_str in (reference_ok_paths or [])[:2]:
            u, b = _encode_path_to_data_url(Path(p_str))
            if u:
                data_urls.append(u)
                b64_list.append(b)
                ref_ok_cnt += 1

        ref_ng_cnt = 0
        for p_str in (reference_ng_paths or [])[:1]:
            u, b = _encode_path_to_data_url(Path(p_str))
            if u:
                data_urls.append(u)
                b64_list.append(b)
                ref_ng_cnt += 1

        prompt = self._build_prompt(
            product_info or {},
            product_standard,
            defect_criteria or list(DEFAULT_CLASS_CODES),
            camera_angle,
            cv_context or {},
            ref_ok_cnt,
            ref_ng_cnt,
            has_prep,
        )

        last_err = "No provider succeeded"
        if openai_key:
            try:
                return self._call_openai_compat("https://api.openai.com/v1/chat/completions", openai_key, OPENAI_MODEL, "openai", prompt, data_urls)
            except Exception as exc:
                logger.warning("OpenAI Vision Judge failed: %s", exc)
                last_err = f"OpenAI API error: {exc}"
        if groq_key:
            try:
                return self._call_openai_compat("https://api.groq.com/openai/v1/chat/completions", groq_key, GROQ_MODEL, "groq", prompt, data_urls)
            except Exception as exc:
                logger.warning("Groq Vision Judge failed: %s", exc)
                last_err = f"Groq API error: {exc}"
        if gemini_key:
            try:
                return self._call_gemini(gemini_key, prompt, b64_list)
            except Exception as exc:
                logger.warning("Gemini Vision Judge failed: %s", exc)
                last_err = f"Gemini API error: {exc}"

        return self._error_result(last_err)

    @staticmethod
    def _error_result(msg: str, provider: str = "none", model: str = "") -> Dict[str, Any]:
        return {
            "available": False,
            "status": "ERROR",
            "source": "ai_vision_proposal",
            "provider": provider,
            "model": model,
            "assessment": "UNCERTAIN",
            "confidence": 0.0,
            "product_identified": False,
            "product_type": "",
            "defects": [],
            "completeness": "UNKNOWN",
            "image_quality": "FAIR",
            "reasoning_summary": f"AI Vision Judge ไม่สามารถประมวลผลได้: {msg}",
            "evidence": [],
            "uncertainties": [msg],
            "advisory_summary_th": "",
            "is_decision_maker": False,
        }

    @staticmethod
    def _build_prompt(
        product_info: Dict[str, Any],
        product_standard: Optional[Dict[str, Any]],
        defect_criteria: List[str],
        camera_angle: str,
        cv_context: Dict[str, Any],
        ref_ok_cnt: int,
        ref_ng_cnt: int,
        has_prep: bool,
    ) -> str:
        taxonomy = list(dict.fromkeys([*DEFAULT_CLASS_CODES, *(normalize_defect_code(c) for c in defect_criteria)]))
        meta = [
            f"Product ID: {product_info.get('product_id') or '(not specified)'}",
            f"Product Name: {product_info.get('product_name') or '-'}",
            f"Camera Angle: {camera_angle}",
            f"Allowed Defect Taxonomy: {', '.join(taxonomy)}",
        ]
        if product_standard:
            if product_standard.get("product_category"):
                meta.append(f"Category: {product_standard['product_category']}")
            if product_standard.get("tolerance_mm") is not None:
                meta.append(f"Tolerance: +/- {product_standard['tolerance_mm']} mm")
            if product_standard.get("notes"):
                meta.append(f"QA Notes: {product_standard['notes']}")

        imgs = ["Image 1: Original Inspection Image (normalized proposed_bbox 0..1 must match Image 1)."]
        idx = 2
        if has_prep:
            imgs.append(f"Image {idx}: Preprocessed Part-Only Crop.")
            idx += 1
        for i in range(ref_ok_cnt):
            imgs.append(f"Image {idx}: Reference OK #{i + 1} (GOOD standard).")
            idx += 1
        for i in range(ref_ng_cnt):
            imgs.append(f"Image {idx}: Reference NG #{i + 1} (DEFECTIVE example).")
            idx += 1

        return (
            "You are a Senior Industrial Multi-Part QC AI Vision Judge. Inspect ONLY the target part in Image 1 against Reference OK/NG images (ignore hands/table/background).\n"
            + "\n".join(meta)
            + "\nImages:\n"
            + "\n".join(imgs)
            + f"\nCV Context: Sharpness={cv_context.get('sharpness')}, Brightness={cv_context.get('brightness')}, PatchCore={cv_context.get('score')}/{cv_context.get('threshold')}.\n"
            "Rules: NEVER invent defects. Use ONLY Allowed Defect Taxonomy codes. Include normalized proposed_bbox [x1,y1,x2,y2] (0..1 on Image 1) for each visible defect. "
            "Respond in concise Thai inside ONLY valid JSON:\n"
            '{"assessment":"OK|NOK|UNCERTAIN","confidence":0.0,"product_identified":true,"product_type":"...",'
            '"defects":[{"type":"CRACK","severity":"HIGH","description":"...","location_description":"...","proposed_bbox":[0.2,0.2,0.4,0.4]}],'
            '"completeness":"COMPLETE|INCOMPLETE|UNKNOWN","image_quality":"GOOD|FAIR|POOR",'
            '"reasoning_summary":"...","evidence":[],"uncertainties":[],"advisory_summary_th":"..."}'
        )

    @staticmethod
    def _call_openai_compat(endpoint: str, api_key: str, model: str, provider: str, prompt: str, data_urls: List[str]) -> Dict[str, Any]:
        content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        for u in data_urls:
            content.append({"type": "image_url", "image_url": {"url": u}})
        with httpx.Client(timeout=18.0) as client:
            r = client.post(
                endpoint,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "temperature": 0.1,
                    "max_tokens": 1000,
                    "response_format": {"type": "json_object"},
                    "messages": [{"role": "user", "content": content}],
                },
            )
        data = r.json()
        if r.status_code != 200:
            raise RuntimeError(data.get("error", {}).get("message", f"HTTP {r.status_code}"))
        text = data["choices"][0]["message"]["content"]
        return _sanitize_judge(json.loads(text), provider, model)

    @staticmethod
    def _call_gemini(api_key: str, prompt: str, b64_list: List[str]) -> Dict[str, Any]:
        parts: List[Dict[str, Any]] = [{"text": prompt}]
        for b64 in b64_list:
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64}})
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={api_key}"
        with httpx.Client(timeout=18.0) as client:
            r = client.post(
                url,
                headers={"Content-Type": "application/json"},
                json={
                    "contents": [{"role": "user", "parts": parts}],
                    "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
                },
            )
        data = r.json()
        if r.status_code != 200:
            raise RuntimeError(data.get("error", {}).get("message", f"HTTP {r.status_code}"))
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        return _sanitize_judge(json.loads(text), "gemini", GEMINI_MODEL)


ai_vision_judge = AIVisionJudgeService()
