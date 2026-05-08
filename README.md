# MindMuse — Mindful Content Discovery Platform

A mindful content discovery platform recommending movies, music, and books based on who you are — mood, culture, personality — not just popularity.

---

## Architecture

```
Frontend (Vite + React + shadcn/ui + Tailwind)
├── Web/Desktop → Vercel deploy
└── Mobile → Expo + Capacitor (Android/iOS)

Backend (Python FastAPI)
├── Agent 1: Retrieval Agent (FAISS vector search + weighted scoring)
├── Agent 2: Presentation Agent (Gemini Flash explanations)
├── Knowledge Base (curated seed data + API enrichment)
└── Deploy → Railway
```

## Two-Agent Design

- **Retrieval Agent** — Takes user profile → vector search → applies 30/30/25/15 weighted scoring → diversity balancing → top 20 candidates
- **Presentation Agent** — Takes candidates → Gemini Flash writes warm explanations → returns formatted results with platform links

## Tech Stack

| Layer | Choice |
|-------|--------|
| Frontend | Vite + React + TypeScript + shadcn/ui + Tailwind |
| Backend | Python FastAPI |
| Vector DB | FAISS (local, free) |
| Embeddings | gte-small (sentence-transformers) |
| LLM | Gemini Flash |
| Data APIs | TMDB, MusicBrainz, OpenLibrary |
| Deploy | Vercel (frontend) + Railway (backend) |

## Quick Start

### Backend

```bash
cd backend
python -m venv venv
.\venv\Scripts\activate   # Windows
# source venv/bin/activate  # Mac/Linux

pip install -r requirements.txt

# Build knowledge base
python db/build_kb.py

# Run API server
python main.py
# API: http://localhost:8000
# Docs: http://localhost:8000/docs
```

### Frontend

```bash
cd mindful-muse-finder
npm install
npm run dev
```

Set `VITE_BACKEND_URL` in `.env` to point to your backend.

## Recommendation Scoring

```
final_score = (0.30 × cultural_proximity)
            + (0.30 × cognitive_value)
            + (0.25 × activity_relevance)
            + (0.15 × popularity)
```

Plus post-score adjustments: novelty bonus, language affinity, regional balance.

## Folder Structure

```
mindful-muse-finder/
├── backend/
│   ├── agents/              # Retrieval + Presentation agents
│   ├── core/                # Config, types, scoring engine, knowledge base
│   ├── embeddings/          # Embedder (gte-small)
│   ├── api/                 # FastAPI routes
│   ├── db/                  # KB builder + enrichment scripts
│   ├── knowledge_base/      # Seed CSV data
│   ├── main.py
│   └── requirements.txt
├── src/                     # React frontend
├── supabase/                # Supabase config
├── mobile/                  # Mobile build docs
└── .github/workflows/       # CI/CD
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/health` | Health check |
| POST | `/api/recommend` | Get recommendations |
| POST | `/api/enrich` | Enrich a content item |
| POST | `/api/suggest` | Submit suggestion |
| GET | `/api/items/{type}` | List items by type |

## Deploy

1. **Backend** → Push to GitHub → Railway auto-deploys from `backend/` folder
2. **Frontend** → Push to GitHub → Vercel auto-deploys

Set environment variables in Railway:
- `GEMINI_API_KEY`
- `TMDB_API_KEY` (optional)
- `FAISS_INDEX_PATH=backend/db/faiss_index.bin`
- `ITEMS_METADATA_PATH=backend/db/items_metadata.json`

## Roadmap

- [x] Phase 1: Foundation — DB schema, seed data, recommendation engine
- [x] Phase 2: Intelligence — weighted scoring, diversity balancing, Gemini explanations
- [ ] Phase 3: Scale — community submissions, duplicate detection
- [ ] Phase 4: Voice — push-to-talk voice agent
