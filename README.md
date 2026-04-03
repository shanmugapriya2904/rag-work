# AI Docs Bot (Split Frontend + Backend + ML)

## Frontend
- `home.html`
- `chat.html`
- `upload.html`
- `apis.html`
- `settings.html`
- Shared files: `static/styles.css`, `static/app.js`

## Backend
- `backend/app.py` (FastAPI server)
- `backend/ml_engine.py` (TF-IDF retrieval + simple answer generation)

## Run
1. Install Python dependencies:
   - `pip install -r backend/requirements.txt`
2. Start backend:
   - `uvicorn backend.app:app --reload`
3. Open `home.html` in browser (or serve the folder with any static server).
