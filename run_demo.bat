@echo off
setlocal
cd /d "%~dp0"

echo ======================================================================
echo DUT_AI: KHOI CHAY HE THONG DEMO ALIGNMENT AND SAFETY
echo ======================================================================
echo Dang kich hoat moi truong ao va mo Gradio Web UI...
echo.

if exist ".\.venv\Scripts\python.exe" (
    ".\.venv\Scripts\python.exe" demo.py --host 127.0.0.1 --port 7860
) else (
    python demo.py --host 127.0.0.1 --port 7860
)

pause
