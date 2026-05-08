from typing import List, Dict, Optional, Tuple
import numpy as np

try:
    import faiss
except ImportError:
    faiss = None

from core.types import ContentItem, ContentType, DiscoveryLevel
from core.config import settings


class KnowledgeBase:
    def __init__(self):
        self.index: Optional[object] = None
        self.items_metadata: List[Dict] = []
        self.items_by_id: Dict[str, ContentItem] = {}
        self._loaded = False

    def load(self, metadata_path: Optional[str] = None, index_path: Optional[str] = None):
        if metadata_path is None:
            metadata_path = settings.ITEMS_METADATA_PATH
        if index_path is None:
            index_path = settings.FAISS_INDEX_PATH

        import json
        import os
        if os.path.exists(metadata_path):
            with open(metadata_path, "r", encoding="utf-8") as f:
                raw_items = json.load(f)
                self.items_metadata = raw_items
                for raw in raw_items:
                    item = self._dict_to_item(raw)
                    self.items_by_id[item.id] = item

        if faiss and os.path.exists(index_path):
            self.index = faiss.read_index(index_path)
        else:
            self.index = None

        self._loaded = True

    def _dict_to_item(self, d: Dict) -> ContentItem:
        ct = d.get("content_type", "movie")
        try:
            ct_enum = ContentType(ct)
        except (ValueError, TypeError):
            ct_enum = ContentType.MOVIE
        dl = d.get("discovery_level", "curated")
        try:
            dl_enum = DiscoveryLevel(dl)
        except (ValueError, TypeError):
            dl_enum = DiscoveryLevel.CURATED
        return ContentItem(
            id=d.get("id", ""),
            title=d.get("title", ""),
            creator=d.get("creator", ""),
            year=d.get("year", 0) or 0,
            content_type=ct_enum,
            language=d.get("language", "") or "",
            country=d.get("country", "") or "",
            region=d.get("region", "") or "",
            cultural_tags=d.get("cultural_tags") or [],
            cognitive_tags=d.get("cognitive_tags") or [],
            mood_tags=d.get("mood_tags") or [],
            style_tags=d.get("style_tags") or [],
            festival_tags=d.get("festival_tags") or [],
            diaspora_relevance=d.get("diaspora_relevance") or [],
            discovery_level=dl_enum,
            activity_mappings=d.get("activity_mappings") or {},
            cognitive_value_score=float(d.get("cognitive_value_score") or 0.5),
            normalized_popularity=float(d.get("normalized_popularity") or 0.5),
            embedding=d.get("embedding"),
            external_ids=d.get("external_ids") or {},
            cover_image_url=d.get("cover_image_url", "") or "",
            description=d.get("description", "") or "",
            source=d.get("source", "seed") or "seed",
            verification_status=d.get("verification_status", "approved") or "approved",
            created_at=d.get("created_at", "") or "",
            updated_at=d.get("updated_at", "") or "",
        )

    def search(
        self,
        query_embedding: np.ndarray,
        content_type: Optional[str] = None,
        top_k: int = 100,
        min_score: float = 0.55,
    ) -> List[Tuple[ContentItem, float]]:
        if self.index is None or self.index.ntotal == 0:
            return self._fallback_search(query_embedding, top_k)

        dim = self.index.d
        if isinstance(query_embedding, list):
            query_embedding = np.array(query_embedding, dtype=np.float32)
        if query_embedding.shape[0] != dim:
            query_embedding = np.resize(query_embedding, dim)
        query_embedding = query_embedding.reshape(1, -1)
        faiss.normalize_L2(query_embedding)

        scores, indices = self.index.search(query_embedding.astype(np.float32), min(top_k * 2, self.index.ntotal))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.items_metadata):
                continue
            if float(score) < min_score:
                continue
            item_dict = self.items_metadata[idx]
            item = self.items_by_id.get(item_dict["id"])
            if item is None:
                item = self._dict_to_item(item_dict)
            if content_type and item.content_type.value != content_type:
                continue
            results.append((item, float(score)))

        return results[:top_k]

    def _fallback_search(
        self, query_embedding: np.ndarray, top_k: int
    ) -> List[Tuple[ContentItem, float]]:
        items = list(self.items_by_id.values())
        if not items:
            return []

        scored = []
        for item in items:
            if item.embedding:
                item_emb = np.array(item.embedding, dtype=np.float32)
                item_emb = item_emb.reshape(1, -1)
                faiss.normalize_L2(item_emb)
                score = float(np.dot(query_embedding.flatten(), item_emb.flatten()))
            else:
                score = 0.5
            scored.append((item, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def get_by_type(self, content_type: str) -> List[ContentItem]:
        return [
            item for item in self.items_by_id.values()
            if item.content_type.value == content_type
        ]

    def get_by_id(self, item_id: str) -> Optional[ContentItem]:
        return self.items_by_id.get(item_id)

    def add_item(self, item: ContentItem):
        self.items_by_id[item.id] = item
        raw = self._item_to_dict(item)
        if raw not in self.items_metadata:
            self.items_metadata.append(raw)

    def _item_to_dict(self, item: ContentItem) -> Dict:
        return {
            "id": item.id,
            "title": item.title,
            "creator": item.creator,
            "year": item.year,
            "content_type": item.content_type.value,
            "language": item.language,
            "country": item.country,
            "region": item.region,
            "cultural_tags": item.cultural_tags,
            "cognitive_tags": item.cognitive_tags,
            "mood_tags": item.mood_tags,
            "style_tags": item.style_tags,
            "festival_tags": item.festival_tags,
            "diaspora_relevance": item.diaspora_relevance,
            "discovery_level": item.discovery_level.value,
            "activity_mappings": item.activity_mappings,
            "cognitive_value_score": item.cognitive_value_score,
            "normalized_popularity": item.normalized_popularity,
            "embedding": item.embedding,
            "external_ids": item.external_ids,
            "cover_image_url": item.cover_image_url,
            "description": item.description,
            "source": item.source,
            "verification_status": item.verification_status,
            "created_at": item.created_at,
            "updated_at": item.updated_at,
        }

    @property
    def item_count(self) -> int:
        return len(self.items_by_id)

    @property
    def is_loaded(self) -> bool:
        return self._loaded
