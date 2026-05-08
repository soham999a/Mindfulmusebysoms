import json
import time
from typing import List, Optional, Dict, Any
import os

from core.types import ScoredItem, UserProfile, ContentType
from core.config import settings

try:
    import google.generativeai as genai
    GOOGLE_AI_AVAILABLE = True
except ImportError:
    GOOGLE_AI_AVAILABLE = False


class PresentationAgent:
    """
    Agent 2: Takes raw results from Agent 1 → Gemini Flash generates explanations → returns formatted response.
    """

    def __init__(self):
        self.gemini_model = None
        self._client = None
        if GOOGLE_AI_AVAILABLE and settings.GEMINI_API_KEY:
            genai.configure(api_key=settings.GEMINI_API_KEY)
            self.gemini_model = genai.GenerativeModel(settings.GEMINI_MODEL)
            print(f"Gemini model initialized: {settings.GEMINI_MODEL}")

    def format_recommendations(
        self,
        scored_items: List[ScoredItem],
        user: UserProfile,
        max_items: int = 8,
    ) -> List[Dict[str, Any]]:
        top_items = scored_items[:max_items]

        if not self.gemini_model:
            return [self._format_item_fallback(item, user) for item in top_items]

        items_json = self._build_items_json(top_items)
        user_json = self._build_user_json(user)
        prompt = self._build_explanation_prompt(items_json, user_json)

        try:
            response = self.gemini_model.generate_content(prompt)
            parsed = self._parse_gemini_response(response.text, top_items)
            if parsed:
                return parsed
        except Exception as e:
            print(f"Gemini explanation error: {e}")

        return [self._format_item_fallback(item, user) for item in top_items]

    def format_single_recommendation(
        self,
        item: ScoredItem,
        user: UserProfile,
    ) -> Dict[str, Any]:
        if not self.gemini_model:
            return self._format_item_fallback(item, user)

        items_json = self._build_items_json([item])
        user_json = self._build_user_json(user)
        prompt = self._build_explanation_prompt(items_json, user_json, single=True)

        try:
            response = self.gemini_model.generate_content(prompt)
            parsed = self._parse_gemini_response(response.text, [item])
            if parsed:
                return parsed[0]
        except Exception as e:
            print(f"Gemini explanation error: {e}")

        return self._format_item_fallback(item, user)

    def generate_platform_links(
        self,
        item: ScoredItem,
        title: str,
        creator: str,
    ) -> Dict[str, str]:
        content_type = item.item.content_type.value
        links = {}

        if content_type == "movie":
            links = {
                "imdb": f"https://www.imdb.com/search/title?title={title.replace(' ', '+')}",
                "rotten_tomatoes": f"https://www.rottentomatoes.com/search?search={title.replace(' ', '+')}",
                "youtube": f"https://www.youtube.com/results?search_query={title.replace(' ', '+')}+trailer",
                "prime": f"https://www.amazon.com/s?k={title.replace(' ', '+')}+movie",
            }
        elif content_type == "music":
            links = {
                "youtube": f"https://www.youtube.com/results?search_query={title.replace(' ', '+')}+{creator.replace(' ', '+')}",
                "spotify": f"https://open.spotify.com/search/{title.replace(' ', '%20')}",
                "apple_music": f"https://music.apple.com/search?term={title.replace(' ', '%20')}",
                "soundcloud": f"https://soundcloud.com/search?q={title.replace(' ', '%20')}",
            }
        elif content_type == "book":
            links = {
                "goodreads": f"https://www.goodreads.com/search?q={title.replace(' ', '+')}",
                "amazon": f"https://www.amazon.com/s?k={title.replace(' ', '+')}+book",
                "open_library": f"https://openlibrary.org/search?q={title.replace(' ', '+')}",
                "audible": f"https://www.audible.com/search?searchInput={title.replace(' ', '+')}",
            }

        return links

    def _build_items_json(self, items: List[ScoredItem]) -> str:
        items_data = []
        for item in items:
            i = item.item
            items_data.append({
                "title": i.title,
                "creator": i.creator,
                "year": i.year,
                "country": i.country,
                "language": i.language,
                "content_type": i.content_type.value,
                "cultural_tags": i.cultural_tags[:5],
                "cognitive_tags": i.cognitive_tags[:5],
                "mood_tags": i.mood_tags[:5],
                "style_tags": i.style_tags[:5],
                "festival_tags": i.festival_tags[:3],
                "discovery_level": i.discovery_level.value,
                "final_score": round(item.final_score, 3),
                "region_type": item.region_type,
            })
        return json.dumps(items_data, indent=2)

    def _build_user_json(self, user: UserProfile) -> str:
        return json.dumps({
            "origin_country": user.origin_country,
            "preferred_languages": user.preferred_languages,
            "style_preferences": user.style_preferences,
            "personality_traits": user.personality_traits,
            "current_mood": user.current_mood,
            "current_activity": user.current_activity,
            "content_type": user.content_type.value,
            "diaspora_tags": user.diaspora_tags,
        }, indent=2)

    def _build_explanation_prompt(
        self, items_json: str, user_json: str, single: bool = False
    ) -> str:
        count = 1 if single else 8
        return f"""You are MindMuse, a mindful content discovery assistant.

User Profile:
{user_json}

Candidate Items:
{items_json}

Select the best {count} match{'es' if count > 1 else ''} and for each:
1. Write a 2-sentence warm explanation of why this fits this user specifically
2. Mention the cultural or cognitive connection
3. Keep the tone personal and warm, not algorithmic
4. Include a match_reasons array with 2-3 short keywords

Return ONLY valid JSON in this exact format:
[
  {{
    "title": "exact item title",
    "year": item year,
    "creator": "creator name",
    "explanation": "2-sentence warm explanation",
    "match_reasons": ["reason1", "reason2", "reason3"],
    "is_regional": true/false,
    "discovery_level": "mainstream/curated/niche/rare"
  }}
]

Return exactly {count} items. Return only JSON, no markdown, no commentary."""

    def _parse_gemini_response(
        self, text: str, items: List[ScoredItem]
    ) -> Optional[List[Dict[str, Any]]]:
        try:
            text = text.strip()
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
            text = text.strip()

            parsed = json.loads(text)
            if not isinstance(parsed, list):
                return None

            result = []
            for entry in parsed:
                title = entry.get("title", "")
                matched_item = next(
                    (item for item in items if item.item.title.lower() == title.lower()),
                    items[0] if items else None,
                )
                if matched_item is None:
                    continue

                formatted = {
                    "id": matched_item.item.id,
                    "title": entry.get("title", matched_item.item.title),
                    "year": entry.get("year", matched_item.item.year),
                    "creator": entry.get("creator", matched_item.item.creator),
                    "country": matched_item.item.country,
                    "language": matched_item.item.language,
                    "content_type": matched_item.item.content_type.value,
                    "cultural_tags": entry.get("cultural_tags", matched_item.item.cultural_tags[:3]),
                    "explanation": entry.get("explanation", ""),
                    "match_reasons": entry.get("match_reasons", []),
                    "is_regional": entry.get("is_regional", matched_item.region_type == "local"),
                    "discovery_level": entry.get("discovery_level", matched_item.item.discovery_level.value),
                    "final_score": matched_item.final_score,
                    "platform_links": self.generate_platform_links(
                        matched_item,
                        matched_item.item.title,
                        matched_item.item.creator,
                    ),
                }
                result.append(formatted)

            return result
        except (json.JSONDecodeError, KeyError, IndexError) as e:
            print(f"Failed to parse Gemini response: {e}")
            return None

    def _format_item_fallback(self, item: ScoredItem, user: UserProfile) -> Dict[str, Any]:
        i = item.item
        top_cultural = i.cultural_tags[:3] if i.cultural_tags else ["world cinema"]
        return {
            "id": i.id,
            "title": i.title,
            "year": i.year,
            "creator": i.creator,
            "country": i.country,
            "language": i.language,
            "content_type": i.content_type.value,
            "cultural_tags": top_cultural,
            "explanation": f"Recommended for someone from {user.origin_country} who enjoys {', '.join(user.style_preferences[:2]) if user.style_preferences else 'thoughtful content'}.",
            "match_reasons": top_cultural,
            "is_regional": item.region_type == "local",
            "discovery_level": i.discovery_level.value,
            "final_score": round(item.final_score, 3),
            "platform_links": self.generate_platform_links(item, i.title, i.creator),
        }
