from dataclasses import dataclass, field
from typing import List, Optional, Dict
from enum import Enum
import uuid


class ContentType(str, Enum):
    MOVIE = "movie"
    MUSIC = "music"
    BOOK = "book"


class DiscoveryLevel(str, Enum):
    MAINSTREAM = "mainstream"
    CURATED = "curated"
    NICHE = "niche"
    RARE = "rare"


@dataclass
class ContentItem:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    title: str = ""
    creator: str = ""
    year: int = 0
    content_type: ContentType = ContentType.MOVIE
    language: str = ""
    country: str = ""
    region: str = ""

    cultural_tags: List[str] = field(default_factory=list)
    cognitive_tags: List[str] = field(default_factory=list)
    mood_tags: List[str] = field(default_factory=list)
    style_tags: List[str] = field(default_factory=list)
    festival_tags: List[str] = field(default_factory=list)
    diaspora_relevance: List[str] = field(default_factory=list)
    discovery_level: DiscoveryLevel = DiscoveryLevel.CURATED

    activity_mappings: Dict[str, float] = field(default_factory=dict)
    cognitive_value_score: float = 0.0
    normalized_popularity: float = 0.0

    embedding: Optional[List[float]] = None
    external_ids: Dict[str, str] = field(default_factory=dict)
    cover_image_url: str = ""
    description: str = ""
    source: str = "seed"

    verification_status: str = "approved"
    created_at: str = ""
    updated_at: str = ""


@dataclass
class UserProfile:
    user_id: str = ""
    email: str = ""
    origin_country: str = ""
    preferred_languages: List[str] = field(default_factory=list)
    diaspora_tags: List[str] = field(default_factory=list)
    style_preferences: List[str] = field(default_factory=list)
    personality_traits: List[str] = field(default_factory=list)

    current_mood: List[str] = field(default_factory=list)
    current_activity: str = ""
    content_type: ContentType = ContentType.MOVIE

    favorite_titles: List[str] = field(default_factory=list)
    onboarding_completed: bool = False


@dataclass
class ScoredItem:
    item: ContentItem
    final_score: float = 0.0
    cultural_proximity: float = 0.0
    cognitive_value: float = 0.0
    activity_relevance: float = 0.0
    popularity: float = 0.0
    explanation: str = ""
    region_type: str = ""


@dataclass
class RecommendationResponse:
    recommendations: List[ScoredItem]
    total_count: int
    generation_time_ms: float
    user_profile_snapshot: Optional[UserProfile] = None
