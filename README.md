# Hybrid Quantum-Classical Skin Disease Classifier

Skin-lesion screening app (research prototype) trained on 4 classes (**Monkeypox**, **Chickenpox**, **Measles**, **Normal**), grouped as **Monkeypox** vs. **Other (Chickenpox / Measles / Normal)**.

- **Live UI (GitHub Pages):** https://amollange96-pixel.github.io/Hybrid-Quantum-Classical-Skin-Disease-Classifier/

## Run the backend locally

```bash
cd backend
python -m venv venv
# Linux / macOS: source venv/bin/activate
# Windows:       venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` (API docs: `http://127.0.0.1:8000/docs`), or use the GitHub Pages UI and connect it to `http://127.0.0.1:8000` (or your hosted backend URL).

*Not a medical device. Research use only.*
