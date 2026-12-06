"""FastAPI backend serving the GateGuard AI Fake ID Detector UI and verification API."""

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from backend.config import TEMPLATES
from backend.verifier import verify_id_card
from sample_generator import SAMPLE_CATALOG, SAMPLES_DIR, generate_all_samples

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"

app = FastAPI(title="GateGuard AI — Fake ID Card Detector", version="1.0.0")


@app.on_event("startup")
def _ensure_samples() -> None:
    if not SAMPLES_DIR.exists() or len(list(SAMPLES_DIR.glob("*.*"))) < len(SAMPLE_CATALOG):
        generate_all_samples()


app.mount("/samples", StaticFiles(directory=str(SAMPLES_DIR), check_dir=False), name="samples")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found")
    return HTMLResponse(content=index_path.read_text(encoding="utf-8"))


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "templates": [{"key": "auto", "name": "Auto-Detect Institution / Generic"}]
        + [{"key": t.key, "name": t.name} for t in TEMPLATES.values()],
    }


@app.get("/api/samples")
def list_samples():
    _ensure_samples()
    return {
        "samples": [
            {
                **item,
                "url": f"/samples/{item['filename']}",
            }
            for item in SAMPLE_CATALOG
        ]
    }


@app.post("/api/verify")
async def api_verify(
    file: UploadFile = File(...),
    template: Optional[str] = Form("auto"),
):
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(
            status_code=400,
            detail="Could not decode image. Please upload a valid JPG, PNG, BMP, or WEBP photo/scan.",
        )

    report = verify_id_card(raw_bytes, bgr, template_key=template or "auto")
    data = report.to_dict()
    data["filename"] = file.filename or "upload"
    return data


@app.post("/api/verify-sample/{filename}")
def api_verify_sample(filename: str, template: str = "auto"):
    _ensure_samples()
    safe_name = Path(filename).name
    target = SAMPLES_DIR / safe_name
    if not target.exists():
        raise HTTPException(status_code=404, detail="Sample not found")

    raw_bytes = target.read_bytes()
    bgr = cv2.imread(str(target))
    if bgr is None:
        raise HTTPException(status_code=500, detail="Failed to read sample image")

    report = verify_id_card(raw_bytes, bgr, template_key=template)
    data = report.to_dict()
    data["filename"] = safe_name
    return data


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)

