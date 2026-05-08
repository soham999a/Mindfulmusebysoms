import os
import sys
import json
import time

from core.types import UserProfile, ContentType
from core.knowledge_base import KnowledgeBase
from core.config import settings
from embeddings.embedder import Embedder
from agents.retrieval_agent import RetrievalAgent
from agents.presentation_agent import PresentationAgent

def test_pipeline():
    print("=" * 60)
    print("MindMuse Backend -- Quick Test")
    print("=" * 60)

    print("\n1. Loading knowledge base...")
    kb = KnowledgeBase()
    kb.load()
    print(f"   Loaded {kb.item_count} items")

    print("\n2. Loading embedder...")
    embedder = Embedder()
    embedder.load()
    print(f"   Embedder ready: {embedder.is_loaded}")

    print("\n3. Building user profile...")
    user = UserProfile(
        user_id="test_user",
        origin_country="India",
        preferred_languages=["Bengali", "English"],
        style_preferences=["parallel_cinema", "world_folk", "art_cinema"],
        personality_traits=["intellectual", "reflective"],
        current_mood=["contemplative"],
        current_activity="relaxing",
        diaspora_tags=["indian_diaspora"],
        favorite_titles=["Pather Panchali"],
        content_type=ContentType.MOVIE,
    )

    print("\n4. Running Retrieval Agent...")
    retrieval = RetrievalAgent(kb, embedder)
    start = time.time()
    scored_items = retrieval.retrieve(user, content_type="movie", count=10)
    retrieval_time = round((time.time() - start) * 1000, 2)
    print(f"   Retrieved {len(scored_items)} items in {retrieval_time}ms")

    if scored_items:
        print("\n   Top 5 results:")
        for i, item in enumerate(scored_items[:5]):
            print(f"   {i+1}. {item.item.title} ({item.item.country}) -- score: {item.final_score:.3f} [{item.region_type}]")

    print("\n5. Running Presentation Agent...")
    presentation = PresentationAgent()
    formatted = presentation.format_recommendations(scored_items, user, max_items=5)
    print(f"   Formatted {len(formatted)} recommendations")
    for rec in formatted[:3]:
        print(f"\n   {rec['title']} ({rec.get('year', '')})")
        print(f"   {rec['explanation']}")
        print(f"   Match reasons: {rec.get('match_reasons', [])}")

    print("\n" + "=" * 60)
    print("Test complete!")
    print("=" * 60)


if __name__ == "__main__":
    test_pipeline()
