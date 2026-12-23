"""
AI Vision Judge & Advisory Service (Python Backend Adapter).
Reads GROQ_API_KEY or GEMINI_API_KEY strictly from Server Environment Variables ONLY.
Sends Original Image + Preprocessed Foreground Crop + Reference OK/NG Images + Product Standard
and enforces the EXACT Structured JSON Contract:
  {
    "assessment": "OK" | "NOK" | "UNCERTAIN",
    "confidence": float,
    "product_identified": bool,
    "product_type": str,
    "defects": [{type, severity, description, location_description}],
    "completeness": "COMPLETE" | "INCOMPLETE" | "UNKNOWN",
    "image_quality": "GOOD" | "FAIR" | "POOR",
    "reasoning_summary": str,
    "evidence": [str],
    "uncertainties": [str],
    "advisory_summary_th": str
  }
Gracefully degrades to status="NOT_CONFIGURED" or "ERROR" (assessment="UNCERTAIN") without ever crashing inspection.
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

logger = logging.getLogger(__name__)

GROQ_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"
GEMINI_MODEL = "gemini-2.5-flash"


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
                "type": str(d.get("type", "SURFACE_DEFECT")).strip().upper(),
                "severity": sev if sev in ("LOW", "MEDIUM", "HIGH") else "MEDIUM",
                "description": str(d.get("description", "")).strip(),
                "location_description": str(d.get("location_description", "บนตัวชิ้นงาน")).strip(),
            })

    evidence = [str(e).strip() for e in (raw.get("evidence") or []) if str(e).strip()]
    uncertainties = [str(u).strip() for u in (raw.get("uncertainties") or []) if str(u).strip()]

    # Anti-hallucination guardrails
    if assessment == "NOK" and not defects and completeness != "INCOMPLETE":
        assessment = "UNCERTAIN"
        uncertainties.append("AI Vision ระบุ NOK โดยไม่มีหลักฐานตำหนิชัดเจน")
    if image_quality == "POOR" and assessment == "OK":
        assessment = "UNCERTAIN"
        confidence = min(confidence, 0.4)
        uncertainties.push("คุณภาพภาพต่ำ (POOR)") if hasattr(uncertainties, "push") else uncertainties.append("คุณภาพภาพต่ำ (POOR)")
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
        groq_key = os.environ.get("GROQ_API_KEY", "").strip()
        gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
        return {
            "configured": bool(groq_key or gemini_key),
            "groq_configured": bool(groq_key),
            "gemini_configured": bool(gemini_key),
            "model": GROQ_MODEL if groq_key else (GEMINI_MODEL if gemini_key else "NOT_CONFIGURED"),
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
        cv_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        groq_key = os.environ.get("GROQ_API_KEY", "").strip()
        gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not groq_key and not gemini_key:
            return {
                "available": False,
                "status": "NOT_CONFIGURED",
                "provider": "none",
                "model": "NOT_CONFIGURED",
                "assessment": "UNCERTAIN",
                "confidence": 0.0,
                "product_identified": False,
                "product_type": "",
                "defects": [],
                "completeness": "UNKNOWN",
                "image_quality": "FAIR",
                "reasoning_summary": "ยังไม่ได้ตั้งค่า GROQ_API_KEY หรือ GEMINI_API_KEY ฝั่งเซิร์ฟเวอร์ (ระบบใช้ผลจาก PatchCore/YOLO/OpenCV)",
                "evidence": [],
                "uncertainties": ["AI Vision Judge ยังไม่ได้เปิดใช้งาน API Key"],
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
            defect_criteria or [],
            cv_context or {},
            ref_ok_cnt,
            ref_ng_cnt,
            has_prep,
        )

        if groq_key:
            try:
                return self._call_groq(groq_key, prompt, data_urls)
            except Exception as exc:
                logger.warning("Groq Vision Judge failed: %s", exc)
                if not gemini_key:
                    return self._error_result(f"Groq API error: {exc}", provider="groq", model=GROQ_MODEL)

        if gemini_key:
            try:
                return self._call_gemini(gemini_key, prompt, b64_list)
            except Exception as exc:
                logger.warning("Gemini Vision Judge failed: %s", exc)
                return self._error_result(f"Gemini API error: {exc}", provider="gemini", model=GEMINI_MODEL)

        return self._error_result("No vision provider succeeded")

    @staticmethod
    def _error_result(msg: str, provider: str = "none", model: str = "") -> Dict[str, Any]:
        return {
            "available": False,
            "status": "ERROR",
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
        cv_context: Dict[str, Any],
        ref_ok_cnt: int,
        ref_ng_cnt: int,
        has_prep: bool,
    ) -> str:
        meta = [
            f"Product ID: {product_info.get('product_id') or '(not specified)'}",
            f"Product Name: {product_info.get('product_name') or '-'}",
            f"Defect Criteria: {', '.join(defect_criteria) if defect_criteria else 'Scratch, Crack, Tear, Dent, Missing Part, Surface Defect'}",
        ]
        if product_standard:
            if product_standard.get("tolerance_mm") is not None:
                meta.append(f"Tolerance: +/- {product_standard['tolerance_mm']} mm")
            if product_standard.get("notes"):
                meta.append(f"QA Notes: {product_standard['notes']}")

        imgs = ["Image 1: Original Inspection Image (target part to inspect)."]
        idx = 2
        if has_prep:
            imgs.append(f"Image {idx}: Preprocessed Foreground Crop.")
            idx += 1
        for i in range(ref_ok_cnt):
            imgs.append(f"Image {idx}: Reference OK Image #{i + 1} (GOOD standard).")
            idx += 1
        for i in range(ref_ng_cnt):
            imgs.append(f"Image {idx}: Reference NG Image #{i + 1} (DEFECTIVE example).")
            idx += 1

        return (
            "You are a Senior Industrial QC AI Vision Judge. Inspect Image 1 (and crop if given) against Reference OK/NG images, ignoring background/shadows.\n"
            + "\n".join(meta)
            + "\nImages:\n"
            + "\n".join(imgs)
            + f"\nCV Context: Sharpness={cv_context.get('sharpness')}, Brightness={cv_context.get('brightness')}, PatchCore Score={cv_context.get('score')}/{cv_context.get('threshold')}.\n"
            "Rules: NEVER invent defects. Minor lighting/angle changes are NOT defects. Return UNCERTAIN with confidence 0.0 if image is blurry/unclear. "
            "Respond in concise Thai inside ONLY valid JSON:\n"
            '{"assessment":"OK|NOK|UNCERTAIN","confidence":0.0,"product_identified":true,"product_type":"...",'
            '"defects":[{"type":"SCRATCH|CRACK|TEAR|DENT|MISSING_PART|INCOMPLETE|SURFACE_DEFECT","severity":"LOW|MEDIUM|HIGH","description":"...","location_description":"..."}],'
            '"completeness":"COMPLETE|INCOMPLETE|UNKNOWN","image_quality":"GOOD|FAIR|POOR",'
            '"reasoning_summary":"...","evidence":[],"uncertainties":[],"advisory_summary_th":"..."}'
        )

    @staticmethod
    def _call_groq(api_key: str, prompt: str, data_urls: List[str]) -> Dict[str, Any]:
        content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        for u in data_urls:
            content.append({"type": "image_url", "image_url": {"url": u}})
        with httpx.Client(timeout=18.0) as client:
            r = client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": GROQ_MODEL,
                    "temperature": 0.1,
                    "max_tokens": 900,
                    "response_format": {"type": "json_object"},
                    "messages": [{"role": "user", "content": content}],
                },
            )
        data = r.json()
        if r.status_code != 200:
            raise RuntimeError(data.get("error", {}).get("message", f"HTTP {r.status_code}"))
        text = data["choices"][0]["message"]["content"]
        return _sanitize_judge(json.loads(text), "groq", GROQ_MODEL)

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
