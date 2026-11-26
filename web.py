"""
Web interface (FastAPI). Run:  python web.py   ->  http://127.0.0.1:8000
API docs at http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import re
import threading
import webbrowser

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel

from app import classifier as clf
from app import encoder
from app.emails import from_eml_bytes, from_eml_file, from_text
from app.kpis import run as run_kpis
from app.outputs import FileLocked, read_json, read_log
from app.pipeline import BASE, Triage, load_config, paths
from app.providers import ProviderError

HOST, PORT = "127.0.0.1", 8000
SAMPLES = BASE / "data" / "samples"
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

app = FastAPI(title="Service Email Triage", description="AI reads, code verifies, rules decide.")


@app.exception_handler(ProviderError)
async def _provider(_, e):
    return JSONResponse({"detail": str(e)}, status_code=422)


@app.exception_handler(FileLocked)
async def _locked(_, e):
    return JSONResponse({"detail": str(e)}, status_code=409)


def triage() -> Triage:
    return Triage(load_config())        # config re-read on every request


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index():
    return (BASE / "web" / "index.html").read_text(encoding="utf-8")


@app.get("/api/status")
def status():
    cfg = load_config()
    ai = cfg.get("ai", {})
    kind = ai.get("provider", "demo")
    model = ai.get(kind, {}).get("model") if kind != "demo" else None
    return {"provider": kind, "model": model, "tickets": len(read_log(paths(cfg).log)),
            "second_opinion": clf.available(),
            "manual_search": "embeddings" if encoder.available() else "tf-idf"}


@app.get("/api/samples")
def samples():
    out = []
    for f in sorted(SAMPLES.glob("*.eml")):
        e = from_eml_file(f)
        out.append({"id": f.stem, "from": e.sender_name or e.sender_email, "subject": e.subject, "body": e.body})
    return out


@app.post("/api/triage/sample/{sample_id}")
def triage_sample(sample_id: str):
    f = (SAMPLES / f"{sample_id}.eml").resolve()
    if f.parent != SAMPLES.resolve() or not f.exists():
        raise HTTPException(404, "Sample not found")
    return triage().process(from_eml_file(f))


@app.post("/api/triage/upload")
async def triage_upload(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".eml"):
        raise HTTPException(400, "Upload an .eml file (save the email from Outlook or Gmail as .eml).")
    return triage().process(from_eml_bytes(await file.read(), source=file.filename))


class PastedEmail(BaseModel):
    sender: str = ""
    subject: str = ""
    body: str


@app.post("/api/triage/text")
def triage_text(p: PastedEmail):
    if len(p.body.strip()) < 10:
        raise HTTPException(400, "Paste the text of the email.")
    return triage().process(from_text(p.body, p.sender, p.subject))


@app.get("/api/tickets")
def tickets():
    rows = read_log(paths(load_config()).log)
    return [{"ticket": r["Ticket"], "received": r["Received"], "from": r["From"], "subject": r["Subject"],
             "priority": r["Priority"], "team": r["Team"], "warranty": r["Warranty"],
             "review": r["Needs review"]} for r in reversed(rows)]


def _ticket_id(tid: str) -> str:
    if not re.fullmatch(r"SR-\d{4}-\d{4}", tid):
        raise HTTPException(404, "Ticket not found")
    return tid


@app.get("/api/tickets/{tid}")
def ticket(tid: str):
    t = read_json(paths(load_config()).tickets, _ticket_id(tid))
    if t is None:
        raise HTTPException(404, "Ticket not found")
    return t


@app.get("/api/tickets/{tid}/reply.eml")
def ticket_reply(tid: str):
    f = paths(load_config()).replies / f"{_ticket_id(tid)}.eml"
    if not f.exists():
        raise HTTPException(404, "Reply not found")
    return FileResponse(f, media_type="message/rfc822", filename=f.name)


@app.get("/api/tickets/{tid}/ticket.json")
def ticket_json(tid: str):
    f = paths(load_config()).tickets / f"{_ticket_id(tid)}.json"
    if not f.exists():
        raise HTTPException(404, "Ticket not found")
    return FileResponse(f, media_type="application/json", filename=f.name)


@app.get("/api/kpis")
def kpis():
    return run_kpis(BASE / "data" / "erp.sql", paths(load_config()).db)


@app.post("/api/kpis/demo-backlog")
def demo_backlog():
    """Replaces the KPI data with the 250 labelled evaluation emails (demo only)."""
    import tools.seed_backlog as seed
    seed.main()
    return {"ok": True}


@app.get("/api/log.xlsx")
def log_xlsx():
    f = paths(load_config()).log
    if not f.exists():
        raise HTTPException(404, "No tickets yet")
    return FileResponse(f, media_type=XLSX, filename=f.name)


def main():
    url = f"http://{HOST}:{PORT}"
    print(f"\nService Email Triage running at {url}\nClose this window to stop it.\n")
    threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")


if __name__ == "__main__":
    main()
