from typing import List, Optional
import numpy as np
import os
import sys

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

from core.config import settings
from core.types import ContentItem, UserProfile


class Embedder:
    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or settings.EMBEDDING_MODEL
        self.model = None
        self._loaded = False

    def load(self):
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            print("WARNING: sentence-transformers not installed. Using mock embeddings.")
            self._loaded = True
            return

        try:
            self.model = SentenceTransformer(self.model_name)
            self._loaded = True
            print(f"Embedding model loaded: {self.model_name}")
        except Exception as e:
            print(f"WARNING: Could not load embedding model: {e}")
            print("Using mock embeddings for development.")
            self._loaded = True

    def embed_text(self, text: str) -> List[float]:
        if self.model is None:
            return self._mock_embedding(text)

        embedding = self.model.encode(text, normalize_embeddings=True)
        return embedding.tolist()

    def embed_content_item(self, item: ContentItem) -> List[float]:
        parts = [
            f"Title: {item.title}",
            f"Creator: {item.creator}",
            f"Description: {item.description}",
            f"Country: {item.country}",
            f"Language: {item.language}",
        ]

        if item.cultural_tags:
            parts.append(f"Cultural tags: {', '.join(item.cultural_tags)}")
        if item.cognitive_tags:
            parts.append(f"Cognitive tags: {', '.join(item.cognitive_tags)}")
        if item.mood_tags:
            parts.append(f"Mood tags: {', '.join(item.mood_tags)}")
        if item.style_tags:
            parts.append(f"Style tags: {', '.join(item.style_tags)}")
        if item.festival_tags:
            parts.append(f"Festival tags: {', '.join(item.festival_tags)}")

        if item.year:
            parts.append(f"Year: {item.year}")

        text = " | ".join(parts)
        return self.embed_text(text)

    def embed_user_profile(self, user: UserProfile) -> List[float]:
        parts = [
            f"User from {user.origin_country}",
            f"Preferred languages: {', '.join(user.preferred_languages)}",
            f"Content type: {user.content_type.value}",
        ]

        if user.style_preferences:
            parts.append(f"Style preferences: {', '.join(user.style_preferences)}")
        if user.personality_traits:
            parts.append(f"Personality traits: {', '.join(user.personality_traits)}")
        if user.current_mood:
            parts.append(f"Current mood: {', '.join(user.current_mood)}")
        if user.current_activity:
            parts.append(f"Current activity: {user.current_activity}")
        if user.diaspora_tags:
            parts.append(f"Diaspora background: {', '.join(user.diaspora_tags)}")
        if user.favorite_titles:
            parts.append(f"Known favorites: {', '.join(user.favorite_titles)}")

        text = " | ".join(parts)
        return self.embed_text(text)

    def _mock_embedding(self, text: str) -> List[float]:
        np.random.seed(sum(ord(c) for c in text))
        emb = np.random.randn(settings.EMBEDDING_DIM)
        emb = emb / np.linalg.norm(emb)
        return emb.tolist()

    def batch_embed_items(self, items: List[ContentItem]) -> List[List[float]]:
        texts = [self._item_to_text(item) for item in items]
        if self.model is None:
            return [self._mock_embedding(t) for t in texts]

        embeddings = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
        return [e.tolist() for e in embeddings]

    def _item_to_text(self, item: ContentItem) -> str:
        parts = [
            f"Title: {item.title}",
            f"Creator: {item.creator}",
            f"Description: {item.description}",
            f"Country: {item.country}",
            f"Language: {item.language}",
        ]
        if item.cultural_tags:
            parts.append(f"Cultural tags: {', '.join(item.cultural_tags)}")
        if item.cognitive_tags:
            parts.append(f"Cognitive tags: {', '.join(item.cognitive_tags)}")
        if item.mood_tags:
            parts.append(f"Mood tags: {', '.join(item.mood_tags)}")
        if item.style_tags:
            parts.append(f"Style tags: {', '.join(item.style_tags)}")
        return " | ".join(parts)

    @property
    def is_loaded(self) -> bool:
        return self._loaded
