"""
Mobile Quality Inspection System — FastAPI Application Entrypoint.
Serves:
  - REST APIs under /api/...
  - Uploaded & annotated inspection media under /uploads, /results, /training_data
  - Frontend static web app (when running locally on Windows / LAN Wi-Fi)
  - Full CORS enabled so Vercel-hosted frontend can connect to local/cloud FastAPI backend
"""

from __future__ import annotations

import logging
import socket
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.api import inspection_router, management_router
from backend.database import (
    BASE_DIR,
    RESULTS_DIR,
    TRAINING_DIR,
    UPLOADS_DIR,
    init_db,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

init_db()

app = FastAPI(
    title="Mobile Quality Inspection System API",
    description="Industrial QC Web Application powered by Ultralytics YOLO + OpenCV + 10-Point Verification",
    version="1.0.0",
)

# Allow Vercel frontend & mobile devices on local Wi-Fi
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# API Routers
app.include_router(inspection_router)
app.include_router(management_router)

# Static Media Directories
app.mount("/uploads", StaticFiles(directory=str(UPLOADS_DIR)), name="uploads")
app.mount("/results", StaticFiles(directory=str(RESULTS_DIR)), name="results")
app.mount("/training_data", StaticFiles(directory=str(TRAINING_DIR)), name="training_data")

# Serve Frontend statically for easy local / Wi-Fi testing (while keeping frontend/ strictly decoupled for Vercel)
FRONTEND_DIR = BASE_DIR / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


def get_local_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


if __name__ == "__main__":
    import uvicorn

    local_ip = get_local_ip()
    logger.info("Starting Quality Inspection Backend on http://%s:8000", local_ip)
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=False)
