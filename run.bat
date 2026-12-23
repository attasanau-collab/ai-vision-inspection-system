@echo off
chcp 65001 >nul
title Mobile Quality Inspection System (PatchCore wide_resnet50_2 · Anomalib)
echo ========================================================================
echo   MOBILE QUALITY INSPECTION — Anomalib PatchCore (wide_resnet50_2)
echo ========================================================================
echo.

cd /d "%~dp0"

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found. Please install Python 3.10+ and add it to PATH.
    pause
    exit /b 1
)

echo [1/3] Checking Python dependencies (Anomalib PatchCore + OpenCV + FastAPI)...
python -c "import fastapi, uvicorn, cv2, anomalib, torch, torchvision, numpy, PIL, fpdf, httpx" >nul 2>&1
if errorlevel 1 (
    echo [INFO] Installing required packages from requirements.txt...
    pip install -r requirements.txt
)

echo [2/3] Detecting local Wi-Fi IP address for mobile phone access...
for /f "tokens=2 delims=:" %%a in ('ipconfig ^| findstr /i "IPv4"') do (
    for /f "tokens=1" %%b in ("%%a") do (
        echo   - Local Wi-Fi URL : http://%%b:8000
    )
)
echo   - Local PC URL    : http://localhost:8000
echo   - API Docs        : http://localhost:8000/docs
echo.
echo [TIP] Mobile browsers require HTTPS for live WebRTC camera preview:
echo       Option A: Deploy frontend to Vercel (HTTPS) and set Backend URL in Settings
echo                 (use Cloudflare Tunnel: cloudflared tunnel --url http://localhost:8000)
echo       Option B: Use the 'กล้องมือถือ (Native)' or 'เลือกจาก Gallery' button over LAN HTTP.
echo.
echo [3/3] Starting FastAPI Quality Inspection Server...
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
pause
