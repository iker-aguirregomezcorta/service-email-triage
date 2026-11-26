#!/usr/bin/env sh
# Start Service Email Triage (macOS / Linux).
cd "$(dirname "$0")"
python3 -c "import fastapi, uvicorn, httpx, openpyxl, multipart, pydantic, sklearn" 2>/dev/null || python3 -m pip install -r requirements.txt
python3 web.py
