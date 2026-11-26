@echo off
REM Double-click to open Service Email Triage in your browser.
cd /d "%~dp0"
python -c "import fastapi, uvicorn, httpx, openpyxl, multipart, pydantic, sklearn" 2>nul || (
  echo Installing dependencies, first run only...
  python -m pip install -r requirements.txt
)
python web.py
pause
