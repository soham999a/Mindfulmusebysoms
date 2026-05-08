# MindMuse Backend

## Quick Start

```bash
cd backend
python -m venv venv
.\venv\Scripts\activate   # Windows
source venv/bin/activate  # Mac/Linux

pip install -r requirements.txt

# Build the knowledge base
python db/build_kb.py

# Run the API server
python main.py
```

API will be available at `http://localhost:8000`
- Docs: `http://localhost:8000/docs`
- Health: `http://localhost:8000/api/health`

## Environment Variables

Copy `.env.example` to `.env` and fill in:

```
GEMINI_API_KEY=your_key
TMDB_API_KEY=your_key   # optional
FAISS_INDEX_PATH=backend/db/faiss_index.bin
ITEMS_METADATA_PATH=backend/db/items_metadata.json
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/health` | Health check |
| POST | `/api/recommend` | Get recommendations |
| POST | `/api/enrich` | Enrich a content item |
| POST | `/api/suggest` | Submit a content suggestion |
| GET | `/api/items/{type}` | List items by type |

## Deploy to Railway

1. Push to GitHub
2. Connect repo to Railway
3. Set environment variables
4. Railway auto-detects FastAPI from `main.py`

## Architecture

```
User Input
    ↓
Frontend (Next.js/Expo)
    ↓
POST /api/recommend
    ↓
Agent 1: RetrievalAgent → FAISS vector search + weighted scoring
    ↓
Agent 2: PresentationAgent → Gemini Flash explanations
    ↓
Formatted JSON response → Frontend
```

## Two-Agent Design

- **Retrieval Agent** (`agents/retrieval_agent.py`): Takes user profile → vector search → applies 30/30/25/15 weighted scoring → diversity balancing → top 20 candidates
- **Presentation Agent** (`agents/presentation_agent.py`): Takes candidates → Gemini Flash writes warm explanations → returns formatted results with platform links
