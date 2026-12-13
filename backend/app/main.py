import os
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from .model import Predictor

BASE = Path(__file__).resolve().parent.parent
app = FastAPI(title="Monkeypox Screening API (research prototype)")
app.add_middleware(CORSMiddleware, allow_origins=os.getenv("ALLOWED_ORIGINS", "*").split(","),
                   allow_methods=["POST", "GET", "OPTIONS"], allow_headers=["*"])


@app.middleware("http")
async def add_private_network_header(request, call_next):
    if request.method == "OPTIONS" and request.headers.get("access-control-request-private-network") == "true":
        origin = request.headers.get("origin", "*")
        return Response(
            status_code=200,
            headers={
                "Access-Control-Allow-Origin": origin,
                "Access-Control-Allow-Methods": "POST, GET, OPTIONS",
                "Access-Control-Allow-Headers": request.headers.get("access-control-request-headers", "*"),
                "Access-Control-Allow-Private-Network": "true",
            },
        )
    response = await call_next(request)
    response.headers["Access-Control-Allow-Private-Network"] = "true"
    return response
predictor = Predictor(BASE / "weights" / "encoder.pth", BASE / "weights" / "vqc.pt")
MAX_BYTES = 5 * 1024 * 1024


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    if file.content_type not in ("image/jpeg", "image/jpg", "image/pjpeg", "image/png"):
        raise HTTPException(415, "Upload a JPG or PNG image.")
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image too large (max 5 MB).")
    try:
        r = predictor.predict(data)
    except Exception:
        raise HTTPException(422, "Could not read the image.")
    p = r["p_monkeypox_quantum"]
    label = "uncertain" if 0.35 <= p <= 0.65 else ("monkeypox-like" if p > 0.65 else "other")
    return {**r, "label": label,
            "disclaimer": "Research prototype. Not a medical diagnosis. See a clinician."}


app.mount("/", StaticFiles(directory=str(BASE / "static"), html=True), name="static")
