from typing import List, Optional, Dict
import time
import numpy as np

from core.types import ContentItem, UserProfile, ScoredItem, ContentType
from core.config import settings
from core.knowledge_base import KnowledgeBase
from core.scoring_engine import ScoringEngine
from embeddings.embedder import Embedder


class RetrievalAgent:
    """
    Agent 1: Takes user input → searches vector DB → applies weighted scoring → returns matched items.
    """

    def __init__(self, knowledge_base: KnowledgeBase, embedder: Embedder):
        self.kb = knowledge_base
        self.embedder = embedder
        self.scoring_engine = ScoringEngine()

    def retrieve(
        self,
        user: UserProfile,
        content_type: Optional[str] = None,
        search_query: Optional[str] = None,
        count: int = 20,
        enable_diversity: bool = True,
    ) -> List[ScoredItem]:
        start = time.time()

        if search_query:
            query_text = f"{search_query}. User context: {self._profile_to_text(user)}"
        else:
            query_text = self._profile_to_text(user)

        query_embedding = self.embedder.embed_user_profile(user)

        if search_query:
            query_emb_search = self.embedder.embed_text(search_query)
            query_embedding = [(x + y) / 2 for x, y in zip(query_embedding, query_emb_search)]

        query_emb_np = np.array(query_embedding, dtype=np.float32)

        raw_results = self.kb.search(
            query_embedding=query_emb_np,
            content_type=content_type,
            top_k=settings.TOP_CANDIDATES,
            min_score=0.50,
        )

        items_with_scores = []
        for item, similarity in raw_results:
            scored = self.scoring_engine.score_item(item, user)
            scored.item.embedding = None
            items_with_scores.append(scored)

        if enable_diversity:
            items_with_scores = self.scoring_engine.balance_diversity(items_with_scores)
        else:
            items_with_scores = sorted(
                items_with_scores, key=lambda x: x.final_score, reverse=True
            )

        return items_with_scores[:count]

    def retrieve_by_type(
        self,
        user: UserProfile,
        content_type: str,
        count: int = 20,
    ) -> List[ScoredItem]:
        return self.retrieve(
            user=user,
            content_type=content_type,
            count=count,
            enable_diversity=True,
        )

    def _profile_to_text(self, user: UserProfile) -> str:
        parts = [
            f"I am from {user.origin_country}",
            f"I prefer content in: {', '.join(user.preferred_languages)}" if user.preferred_languages else "",
            f"I enjoy: {', '.join(user.style_preferences)}" if user.style_preferences else "",
            f"My current mood is: {', '.join(user.current_mood)}" if user.current_mood else "",
            f"I am currently: {user.current_activity}" if user.current_activity else "",
            f"Looking for: {user.content_type.value}" if user.content_type else "",
        ]
        if user.personality_traits:
            parts.append(f"My personality traits: {', '.join(user.personality_traits)}")
        if user.diaspora_tags:
            parts.append(f"I have diaspora background in: {', '.join(user.diaspora_tags)}")
        if user.favorite_titles:
            parts.append(f"I have enjoyed: {', '.join(user.favorite_titles)}")

        text = " | ".join([p for p in parts if p])
        return text
