import io
from pathlib import Path
import sys

from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.main import app  # noqa: E402

client = TestClient(app)


def _make_jpeg_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (120, 120), (170, 110, 100)).save(buf, format="JPEG")
    return buf.getvalue()


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_ui_served():
    res = client.get("/")
    assert res.status_code == 200
    assert "Skin Lesion Screening" in res.text


def test_predict_valid_image():
    res = client.post(
        "/predict",
        files={"file": ("sample.jpg", _make_jpeg_bytes(), "image/jpeg")},
    )
    assert res.status_code == 200
    body = res.json()
    assert 0.0 <= body["p_monkeypox_quantum"] <= 1.0
    assert 0.0 <= body["p_monkeypox_classical"] <= 1.0
    assert body["label"] in ("monkeypox-like", "uncertain", "other")
    assert "disclaimer" in body


def test_predict_rejects_non_image():
    res = client.post(
        "/predict",
        files={"file": ("notes.txt", b"not an image", "text/plain")},
    )
    assert res.status_code == 415


def test_private_network_preflight():
    res = client.options(
        "/predict",
        headers={
            "Origin": "https://amollange96-pixel.github.io",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Private-Network": "true",
        },
    )
    assert res.status_code == 200
    assert res.headers.get("access-control-allow-private-network") == "true"

