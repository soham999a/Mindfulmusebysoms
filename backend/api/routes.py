from fastapi import APIRouter, HTTPException
from typing import Optional
import time
import json
import numpy as np

from .models import (
    RecommendRequest,
    RecommendResponse,
    HealthResponse,
    EnrichItemRequest,
    EnrichItemResponse,
    SuggestItemRequest,
    SuggestItemResponse,
)
from core.types import UserProfile, ContentType, ContentItem, DiscoveryLevel
from core.knowledge_base import KnowledgeBase
from core.config import settings
from embeddings.embedder import Embedder
from agents.retrieval_agent import RetrievalAgent
from agents.presentation_agent import PresentationAgent

router = APIRouter()

_kb: Optional[KnowledgeBase] = None
_embedder: Optional[Embedder] = None
_retrieval_agent: Optional[RetrievalAgent] = None
_presentation_agent: Optional[PresentationAgent] = None


def get_kb() -> KnowledgeBase:
    global _kb
    if _kb is None:
        _kb = KnowledgeBase()
        _kb.load()
    return _kb


def get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        _embedder = Embedder()
        _embedder.load()
    return _embedder


def get_retrieval_agent() -> RetrievalAgent:
    global _retrieval_agent
    if _retrieval_agent is None:
        _retrieval_agent = RetrievalAgent(get_kb(), get_embedder())
    return _retrieval_agent


def get_presentation_agent() -> PresentationAgent:
    global _presentation_agent
    if _presentation_agent is None:
        _presentation_agent = PresentationAgent()
    return _presentation_agent


@router.get("/health", response_model=HealthResponse)
async def health():
    kb = get_kb()
    embedder = get_embedder()
    pres = get_presentation_agent()

    return HealthResponse(
        status="ok",
        knowledge_base_items=kb.item_count,
        model_loaded=embedder.is_loaded,
        gemini_available=pres.gemini_model is not None,
    )


@router.post("/recommend", response_model=RecommendResponse)
async def recommend(req: RecommendRequest):
    start = time.time()

    try:
        content_type = ContentType(req.content_type)
    except ValueError:
        content_type = ContentType.MOVIE

    user = UserProfile(
        user_id=req.user_id or "",
        origin_country=req.origin_country,
        preferred_languages=req.preferred_languages,
        style_preferences=req.style_preferences,
        personality_traits=req.personality_traits,
        current_mood=req.current_mood,
        current_activity=req.current_activity,
        diaspora_tags=req.diaspora_tags,
        favorite_titles=req.favorite_titles,
        content_type=content_type,
    )

    retrieval = get_retrieval_agent()
    presentation = get_presentation_agent()

    try:
        scored_items = retrieval.retrieve(
            user=user,
            content_type=req.content_type,
            search_query=req.search_query,
            count=min(req.count, settings.MAX_RECOMMENDATIONS),
        )
    except Exception as e:
        print(f"Retrieval error: {e}")
        scored_items = []

    formatted = presentation.format_recommendations(
        scored_items, user, max_items=8
    )

    generation_time_ms = round((time.time() - start) * 1000, 2)

    return RecommendResponse(
        recommendations=formatted,
        total_count=len(formatted),
        generation_time_ms=generation_time_ms,
        content_type=req.content_type,
    )


@router.post("/enrich", response_model=EnrichItemResponse)
async def enrich(req: EnrichItemRequest):
    embedder = get_embedder()

    item = ContentItem(
        title=req.title,
        creator=req.creator,
        content_type=ContentType(req.content_type),
        year=req.year,
        country=req.country,
        language=req.language,
        description=req.description,
    )

    embedding = embedder.embed_content_item(item)

    pres = get_presentation_agent()
    if pres.gemini_model:
        try:
            prompt = f"""Analyze this content item and provide structured metadata.

Title: {req.title}
Creator: {req.creator}
Year: {req.year}
Country: {req.country}
Language: {req.language}
Description: {req.description}

Return ONLY valid JSON:
{{
  "cognitive_tags": ["tag1", "tag2"],
  "mood_tags": ["mood1", "mood2"],
  "activity_mappings": {{"relaxing": 0.9, "focus": 0.7, "evening_unwind": 0.8}},
  "cultural_tags": ["tag1", "tag2"],
  "cognitive_value_score": 0.0-1.0
}}

Return only JSON, no markdown."""
            response = pres.gemini_model.generate_content(prompt)
            parsed = json.loads(response.text.strip())
            return EnrichItemResponse(
                title=req.title,
                cognitive_tags=parsed.get("cognitive_tags", []),
                mood_tags=parsed.get("mood_tags", []),
                activity_mappings=parsed.get("activity_mappings", {}),
                cultural_tags=parsed.get("cultural_tags", []),
                cognitive_value_score=parsed.get("cognitive_value_score", 0.5),
                embedding=embedding,
            )
        except Exception as e:
            print(f"Enrichment error: {e}")

    return EnrichItemResponse(
        title=req.title,
        cognitive_tags=[],
        mood_tags=[],
        activity_mappings={"relaxing": 0.8, "focus": 0.6},
        cultural_tags=[],
        cognitive_value_score=0.5,
        embedding=embedding,
    )


@router.post("/suggest", response_model=SuggestItemResponse)
async def suggest(req: SuggestItemRequest):
    kb = get_kb()

    for item in kb.items_by_id.values():
        title_match = item.title.lower().strip() == req.title.lower().strip()
        creator_match = (
            item.creator.lower().strip() == req.creator.lower().strip()
            if req.creator and item.creator
            else False
        )
        if title_match and creator_match:
            return SuggestItemResponse(
                status="duplicate",
                message=f"'{req.title}' already exists in the knowledge base.",
                duplicate_detected=True,
                duplicate_of=item.title,
            )

    return SuggestItemResponse(
        status="pending",
        message="Your suggestion has been submitted for review and will be added after verification.",
        duplicate_detected=False,
    )


@router.get("/items/{content_type}")
async def get_items(content_type: str):
    kb = get_kb()

    valid_types = ["movie", "music", "book"]
    if content_type not in valid_types:
        raise HTTPException(status_code=400, detail=f"Invalid content type. Must be one of: {valid_types}")

    items = kb.get_by_type(content_type)

    return {
        "count": len(items),
        "items": [
            {
                "id": item.id,
                "title": item.title,
                "creator": item.creator,
                "year": item.year,
                "country": item.country,
                "language": item.language,
                "cultural_tags": item.cultural_tags[:5],
                "cognitive_tags": item.cognitive_tags[:5],
                "discovery_level": item.discovery_level.value,
            }
            for item in items
        ],
    }
