import io
import mimetypes
import os
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from .model import Predictor

BASE = Path(__file__).resolve().parent.parent
SAMPLES_DIR = (BASE / "static" / "samples").resolve()
SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".jfif", ".tif", ".tiff", ".gif"}
SUPPORTED_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/pjpeg",
    "image/png",
    "image/webp",
    "image/bmp",
    "image/x-ms-bmp",
    "image/tiff",
    "image/gif",
}

PRESET_SAMPLES_META = [
    {
        "id": "sample_monkeypox.jpg",
        "title": "Sample 1: Monkeypox",
        "condition": "Monkeypox",
        "condition_id": "monkeypox",
        "badge": "Monkeypox",
        "badge_class": "mpox",
        "pathogen": "Monkeypox virus",
        "description": "Deep raised bumps with a dark center and red ring."
    },
    {
        "id": "sample_chickenpox.jpg",
        "title": "Sample 2: Chickenpox",
        "condition": "Chickenpox",
        "condition_id": "chickenpox",
        "badge": "Chickenpox",
        "badge_class": "cpox",
        "pathogen": "Chickenpox virus",
        "description": "Small surface blisters and scabs at different stages."
    },
    {
        "id": "sample_measles.jpg",
        "title": "Sample 3: Measles",
        "condition": "Measles",
        "condition_id": "measles",
        "badge": "Measles",
        "badge_class": "measles",
        "pathogen": "Measles virus",
        "description": "Blotchy flat red spots without fluid blisters."
    },
    {
        "id": "sample_normal.jpg",
        "title": "Sample 4: Healthy Skin",
        "condition": "Normal",
        "condition_id": "normal",
        "badge": "Healthy",
        "badge_class": "normal",
        "pathogen": "No infection",
        "description": "Clear, healthy skin with no spots or rash."
    },
    {
        "id": "sample1_positive.jpg",
        "title": "Sample 5: Single Raised Bump",
        "condition": "Monkeypox",
        "condition_id": "monkeypox",
        "badge": "Monkeypox",
        "badge_class": "mpox",
        "pathogen": "Monkeypox virus",
        "description": "Single firm bump with redness around it."
    },
    {
        "id": "sample2_cluster.jpg",
        "title": "Sample 6: Group of Bumps",
        "condition": "Monkeypox",
        "condition_id": "monkeypox",
        "badge": "Monkeypox",
        "badge_class": "mpox",
        "pathogen": "Monkeypox virus",
        "description": "Several similar bumps clustered close together."
    },
    {
        "id": "sample3_borderline.jpg",
        "title": "Sample 7: Early Red Spot",
        "condition": "Monkeypox",
        "condition_id": "monkeypox",
        "badge": "Monkeypox",
        "badge_class": "mpox",
        "pathogen": "Monkeypox virus",
        "description": "Early mild red spot for borderline testing."
    },
    {
        "id": "sample4_benign.jpg",
        "title": "Sample 8: Clear Skin Control",
        "condition": "Normal",
        "condition_id": "normal",
        "badge": "Healthy",
        "badge_class": "normal",
        "pathogen": "No infection",
        "description": "Normal skin sample with no active rash."
    }
]

app = FastAPI(title="Skin Lesion Differential Screening & EXAI API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("ALLOWED_ORIGINS", "*").split(","),
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["*"]
)

predictor = Predictor(BASE / "weights" / "encoder.pth", BASE / "weights" / "vqc.pt")
MAX_BYTES = 10 * 1024 * 1024


def _read_and_validate_image(file: UploadFile) -> bytes:
    """Read uploaded image bytes, enforcing size limits and actual Pillow image decoding."""
    content_type = (file.content_type or "").lower().split(";")[0].strip()
    ext = Path(file.filename or "").suffix.lower()

    if content_type and content_type not in SUPPORTED_CONTENT_TYPES and content_type != "application/octet-stream":
        if not content_type.startswith("image/"):
            raise HTTPException(415, "Unsupported file type. Upload a JPG, PNG, WebP, or BMP image.")

    data = file.file.read(MAX_BYTES + 1)
    if not data:
        raise HTTPException(400, "Uploaded file is empty.")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image too large (max 10 MB).")

    if not content_type and ext and ext not in SUPPORTED_IMAGE_EXTS:
        raise HTTPException(415, "Unsupported file extension. Upload a JPG, PNG, WebP, or BMP image.")

    try:
        with Image.open(io.BytesIO(data)) as img:
            img.verify()
    except (UnidentifiedImageError, Exception):
        raise HTTPException(415, "File is not a valid readable image (JPG, PNG, WebP, or BMP).")

    return data


@app.get("/health")
def health():
    return {
        "status": "ok",
        "system": "Skin Lesion EXAI Decision Support Suite",
        "differential_conditions": ["Monkeypox", "Chickenpox", "Measles", "Normal Skin"],
        "model": "Hybrid EfficientNet-B0 + 6-Qubit VQC",
        "qubits": 6
    }


@app.get("/api/samples")
def list_samples():
    samples = []
    known_ids = set()

    for meta in PRESET_SAMPLES_META:
        file_path = SAMPLES_DIR / meta["id"]
        if file_path.is_file():
            known_ids.add(meta["id"])
            samples.append({
                **meta,
                "url": f"/samples/{meta['id']}",
                "size_bytes": file_path.stat().st_size,
                "source": "preset"
            })

    if SAMPLES_DIR.is_dir():
        for idx, file_path in enumerate(sorted(SAMPLES_DIR.iterdir(), key=lambda p: p.name.lower()), start=1):
            if not file_path.is_file() or file_path.name in known_ids:
                continue
            if file_path.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
                continue
            stem_title = file_path.stem.replace("_", " ").replace("-", " ").title()
            samples.append({
                "id": file_path.name,
                "title": f"Case #{200 + idx}: {stem_title}",
                "condition": "Custom",
                "condition_id": "custom",
                "badge": "Library",
                "badge_class": "normal",
                "pathogen": "Clinical Library Asset",
                "description": f"Local library image ({file_path.name}).",
                "url": f"/samples/{file_path.name}",
                "size_bytes": file_path.stat().st_size,
                "source": "directory"
            })

    return {"samples": samples, "count": len(samples)}


@app.get("/samples/{filename}")
def get_sample_file(filename: str):
    file_path = (SAMPLES_DIR / filename).resolve()
    if file_path.parent != SAMPLES_DIR or not file_path.is_file():
        raise HTTPException(404, "Sample image not found.")
    media_type, _ = mimetypes.guess_type(str(file_path))
    return FileResponse(file_path, media_type=media_type or "application/octet-stream")


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    data = _read_and_validate_image(file)
    try:
        r = predictor.predict(data)
    except Exception as e:
        raise HTTPException(422, f"Could not read the image: {str(e)}")
    return {
        **r,
        "disclaimer": "Research prototype. Not a certified clinical diagnosis. Consult a qualified clinician."
    }


@app.post("/explain")
def explain(
    file: UploadFile = File(...),
    colormap: str = Form("turbo")
):
    data = _read_and_validate_image(file)
    try:
        result = predictor.explain(data, colormap=colormap)
    except Exception as e:
        raise HTTPException(422, f"EXAI analysis failed: {str(e)}")
    return result


app.mount("/", StaticFiles(directory=str(BASE / "static"), html=True), name="static")
