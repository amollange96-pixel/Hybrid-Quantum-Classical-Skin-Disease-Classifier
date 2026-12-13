# Monkeypox screening app (research prototype)
cd backend
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
Open http://127.0.0.1:8000   (API docs: /docs)
Not a medical device. Research use only.
