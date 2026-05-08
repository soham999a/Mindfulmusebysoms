from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any


class RecommendRequest(BaseModel):
    user_id: Optional[str] = None
    origin_country: str = "India"
    preferred_languages: List[str] = Field(default_factory=lambda: ["English"])
    style_preferences: List[str] = Field(default_factory=list)
    personality_traits: List[str] = Field(default_factory=list)
    current_mood: List[str] = Field(default_factory=list)
    current_activity: str = ""
    diaspora_tags: List[str] = Field(default_factory=list)
    favorite_titles: List[str] = Field(default_factory=list)
    content_type: str = "movie"
    search_query: Optional[str] = None
    count: int = 20


class HealthResponse(BaseModel):
    status: str
    knowledge_base_items: int
    model_loaded: bool
    gemini_available: bool


class RecommendResponse(BaseModel):
    recommendations: List[Dict[str, Any]]
    total_count: int
    generation_time_ms: float
    content_type: str


class EnrichItemRequest(BaseModel):
    title: str
    creator: str = ""
    content_type: str = "movie"
    year: int = 0
    country: str = ""
    language: str = ""
    description: str = ""


class EnrichItemResponse(BaseModel):
    title: str
    cognitive_tags: List[str]
    mood_tags: List[str]
    activity_mappings: Dict[str, float]
    cultural_tags: List[str]
    cognitive_value_score: float
    embedding: List[float]


class SuggestItemRequest(BaseModel):
    title: str
    creator: str = ""
    content_type: str = "movie"
    language: str = ""
    country: str = ""
    why_recommend: str = ""
    source_links: List[str] = Field(default_factory=list)
    suggested_by: Optional[str] = None


class SuggestItemResponse(BaseModel):
    status: str
    message: str
    duplicate_detected: bool = False
    duplicate_of: Optional[str] = None
