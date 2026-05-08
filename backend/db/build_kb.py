#!/usr/bin/env python3
import os
import csv
import json
import uuid
import argparse
import numpy as np
from datetime import datetime, timezone
import pandas as pd

try:
    import faiss
except ImportError:
    faiss = None

SENTENCE_TRANSFORMERS_AVAILABLE = False
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    pass

KB_BASE = r"C:\Users\dasso\Desktop\mindfulmusicbysomandsom\mindful-muse-finder\knowledge_base"
DB_DIR = r"C:\Users\dasso\Desktop\mindfulmusicbysomandsom\mindful-muse-finder\backend\db"
METADATA_OUT = r"C:\Users\dasso\Desktop\mindfulmusicbysomandsom\mindful-muse-finder\backend\db\items_metadata.json"
FAISS_OUT = r"C:\Users\dasso\Desktop\mindfulmusicbysomandsom\mindful-muse-finder\backend\db\faiss_index.bin"
EMBEDDING_DIM = 384

MOVIE_COLS = ['title','creator','year','country','language','description','cultural_tags','cognitive_tags','mood_tags','style_tags','festival_tags','discovery_level','cognitive_value_score','normalized_popularity']
MUSIC_COLS = ['title','creator','year','country','language','description','cultural_tags','cognitive_tags','mood_tags','style_tags','discovery_level','cognitive_value_score','normalized_popularity']
BOOK_COLS = ['title','creator','year','country','language','description','cultural_tags','cognitive_tags','mood_tags','style_tags','discovery_level','cognitive_value_score','normalized_popularity']


def _split(val):
    if not val or (isinstance(val, float) and pd.isna(val)):
        return []
    return [v.strip() for v in str(val).split(",") if v.strip()]


def _default_activity_mappings(mood_tags):
    tags = str(mood_tags).lower()
    mappings = {"relaxing": 0.8, "focus": 0.7, "evening_unwind": 0.8}
    if "meditative" in tags or "calm" in tags:
        mappings["sleep"] = 0.9
        mappings["reading"] = 0.85
    if "energetic" in tags:
        mappings["workout"] = 0.85
        mappings["focus"] = 0.6
    if "contemplative" in tags or "reflective" in tags:
        mappings["reading"] = 0.9
        mappings["deep_focus"] = 0.8
    return mappings


def _safe_float(val, default=0.5):
    try:
        v = float(val)
        if np.isnan(v):
            return default
        return v
    except (ValueError, TypeError):
        return default


def _safe_int(val, default=0):
    try:
        v = float(val)
        if np.isnan(v):
            return default
        return int(v)
    except (ValueError, TypeError):
        return default


def _safe_str(val):
    if pd.isna(val):
        return ""
    return str(val).strip()


def _item_to_text(item):
    parts = [
        f"Title: {item['title']}",
        f"Creator: {item['creator']}",
        f"Description: {item['description']}",
        f"Country: {item['country']}",
        f"Language: {item['language']}",
    ]
    for key in ["cultural_tags", "cognitive_tags", "mood_tags", "style_tags", "festival_tags"]:
        val = item.get(key)
        if val:
            parts.append(f"{key.replace('_', ' ')}: {', '.join(val) if isinstance(val, list) else val}")
    if item.get("year"):
        parts.append(f"Year: {item['year']}")
    return " | ".join(parts)


def _mock_embedding(text):
    np.random.seed(sum(ord(c) for c in text))
    emb = np.random.randn(EMBEDDING_DIM)
    emb = emb / np.linalg.norm(emb)
    return emb.tolist()


def load_csv_pandas(path, content_type):
    if not os.path.exists(path):
        print(f"CSV not found: {path}")
        return []

    if content_type == "book":
        cols = BOOK_COLS
    elif content_type == "movie":
        cols = MOVIE_COLS
    else:
        cols = MUSIC_COLS

    try:
        df = pd.read_csv(path, encoding="utf-8-sig", header=0, names=cols)
    except Exception as e:
        print(f"Failed to read {path}: {e}")
        return []

    items = []
    now = datetime.now(timezone.utc).isoformat()

    for _, row in df.iterrows():
        title_val = _safe_str(row.get("title"))
        if not title_val:
            continue

        item = {
            "id": str(uuid.uuid4()),
            "title": title_val,
            "creator": _safe_str(row.get("creator")),
            "year": _safe_int(row.get("year")),
            "content_type": content_type,
            "language": _safe_str(row.get("language")),
            "country": _safe_str(row.get("country")),
            "region": "",
            "cultural_tags": _split(row.get("cultural_tags", "")),
            "cognitive_tags": _split(row.get("cognitive_tags", "")),
            "mood_tags": _split(row.get("mood_tags", "")),
            "style_tags": _split(row.get("style_tags", "")),
            "festival_tags": _split(row.get("festival_tags", "")),
            "diaspora_relevance": [],
            "discovery_level": _safe_str(row.get("discovery_level", "curated")) or "curated",
            "activity_mappings": _default_activity_mappings(row.get("mood_tags", "")),
            "cognitive_value_score": _safe_float(row.get("cognitive_value_score")),
            "normalized_popularity": _safe_float(row.get("normalized_popularity")),
            "external_ids": {},
            "cover_image_url": "",
            "description": _safe_str(row.get("description")),
            "source": "seed",
            "verification_status": "approved",
            "created_at": now,
            "updated_at": now,
            "embedding": None,
        }
        items.append(item)
    return items


def build_knowledge_base():
    print("Building MindMuse knowledge base...")
    all_items = []

    kb_subdirs = {
        "movie": os.path.join(KB_BASE, "movies", "movies.csv"),
        "music": os.path.join(KB_BASE, "music", "music.csv"),
        "book": os.path.join(KB_BASE, "books", "books.csv"),
    }

    for content_type, csv_path in kb_subdirs.items():
        items = load_csv_pandas(csv_path, content_type)
        print(f"Loaded {len(items)} {content_type} items from CSV")
        all_items.extend(items)

    if not all_items:
        print("No items found. Exiting.")
        return

    print(f"Total items: {len(all_items)}")

    os.makedirs(DB_DIR, exist_ok=True)

    model = None
    if SENTENCE_TRANSFORMERS_AVAILABLE:
        try:
            model = SentenceTransformer("sentence-transformers/gte-small")
            print("Embedding model loaded: gte-small")
        except Exception as e:
            print(f"Could not load embedding model: {e}")

    print("Generating embeddings...")
    texts = [_item_to_text(item) for item in all_items]

    if model is not None:
        try:
            embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
            embeddings = [e.tolist() for e in embeddings]
        except Exception as e:
            print(f"Embedding error: {e}. Using mock embeddings.")
            embeddings = [_mock_embedding(t) for t in texts]
    else:
        print("Using mock embeddings (no GPU/model)")
        embeddings = [_mock_embedding(t) for t in texts]

    for i, item in enumerate(all_items):
        item["embedding"] = embeddings[i]

    print(f"Saving {len(all_items)} items to {METADATA_OUT}")
    os.makedirs(os.path.dirname(METADATA_OUT), exist_ok=True)
    with open(METADATA_OUT, "w", encoding="utf-8") as f:
        json.dump(all_items, f, indent=2, ensure_ascii=False)

    if faiss is not None and embeddings:
        print("Building FAISS index...")
        dim = len(embeddings[0])
        embeddings_np = np.array(embeddings, dtype=np.float32)
        faiss.normalize_L2(embeddings_np)

        n = len(embeddings_np)
        if n < 100:
            index = faiss.IndexFlatIP(dim)
        else:
            nlist = min(100, n // 10)
            quantizer = faiss.IndexFlatIP(dim)
            index = faiss.IndexIVFFlat(quantizer, dim, nlist)
            index.train(embeddings_np)
        index.add(embeddings_np)

        os.makedirs(os.path.dirname(FAISS_OUT), exist_ok=True)
        faiss.write_index(index, FAISS_OUT)
        print(f"FAISS index saved: {FAISS_OUT} ({n} vectors, dim={dim})")

    print("\nKnowledge base built successfully!")
    print(f"  Items: {len(all_items)}")
    print(f"  Metadata: {METADATA_OUT}")
    print(f"  FAISS index: {FAISS_OUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build MindMuse knowledge base")
    args = parser.parse_args()
    build_knowledge_base()
