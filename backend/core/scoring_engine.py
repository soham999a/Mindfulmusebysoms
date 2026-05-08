from typing import List, Dict, Optional
from core.types import ContentItem, UserProfile, ScoredItem, ContentType
from core.config import settings
import math


class ScoringEngine:
    def __init__(self):
        self.weights = settings.WEIGHTS
        self.adjustments = settings.SCORING_ADJUSTMENTS

    def compute_cultural_proximity(
        self, item: ContentItem, user: UserProfile
    ) -> float:
        score = 0.0

        user_langs = [l.lower() for l in user.preferred_languages]
        item_lang = item.language.lower() if item.language else ""
        if item_lang and any(item_lang in ul for ul in user_langs):
            score += 0.40
        elif item_lang and item_lang in ["english", "bengali"]:
            score += 0.20

        user_country = user.origin_country.lower() if user.origin_country else ""
        item_country = item.country.lower() if item.country else ""
        if user_country and item_country:
            if user_country == item_country:
                score += 0.30
            elif self._is_adjacent_region(user_country, item_country):
                score += 0.15

        user_diaspora = [d.lower() for d in user.diaspora_tags]
        item_diaspora = [d.lower() for d in item.diaspora_relevance]
        if user_diaspora and item_diaspora:
            overlap = set(user_diaspora) & set(item_diaspora)
            score += min(0.20, len(overlap) * 0.10)

        score += 0.10

        return min(1.0, score)

    def compute_cognitive_value(self, item: ContentItem) -> float:
        base_score = item.cognitive_value_score
        return min(1.0, base_score)

    def compute_activity_relevance(
        self, item: ContentItem, activity: str
    ) -> float:
        if not activity or not item.activity_mappings:
            return 0.5

        activity_key = activity.lower().replace(" ", "_")
        activity_key = activity_key.replace("-", "_")

        score = item.activity_mappings.get(activity_key, 0.0)

        if score == 0.0:
            fallback_tags = {
                "relaxing": ["calm", "peaceful", "ambient", "meditative"],
                "focus": ["classical", "instrumental", "ambient", "minimal"],
                "reading": ["literary", "philosophical", "thought_provoking"],
                "sleep": ["ambient", "meditative", "slow", "calm"],
                "evening": ["cinematic", "world", "folk", "classical"],
            }
            for act, tags in fallback_tags.items():
                if any(tag in item.mood_tags + item.style_tags for tag in tags):
                    return 0.6

        return score

    def compute_popularity(self, item: ContentItem) -> float:
        return min(1.0, item.normalized_popularity)

    def apply_adjustments(
        self,
        base_score: float,
        item: ContentItem,
        user: UserProfile,
        seen_recently: bool = False,
        seen_count: int = 0,
    ) -> float:
        final_score = base_score

        if not seen_recently:
            final_score += self.adjustments["novelty_bonus"]

        if seen_count >= 3:
            final_score += self.adjustments["overexposure_penalty"]

        if item.country.lower() == user.origin_country.lower():
            final_score += self.adjustments["regional_balance_boost"]

        item_lang = item.language.lower() if item.language else ""
        user_langs = [l.lower() for l in user.preferred_languages]
        if item_lang and any(item_lang in ul for ul in user_langs):
            final_score += self.adjustments["language_affinity_boost"]

        return max(0.0, min(1.0, final_score))

    def score_item(
        self, item: ContentItem, user: UserProfile, seen_recently: bool = False, seen_count: int = 0
    ) -> ScoredItem:
        cultural = self.compute_cultural_proximity(item, user)
        cognitive = self.compute_cognitive_value(item)
        activity = self.compute_activity_relevance(item, user.current_activity)
        popularity = self.compute_popularity(item)

        base_score = (
            self.weights["cultural_proximity"] * cultural +
            self.weights["cognitive_value"] * cognitive +
            self.weights["activity_relevance"] * activity +
            self.weights["popularity"] * popularity
        )

        final_score = self.apply_adjustments(base_score, item, user, seen_recently, seen_count)

        region_type = self._classify_region(item, user)

        return ScoredItem(
            item=item,
            final_score=final_score,
            cultural_proximity=cultural,
            cognitive_value=cognitive,
            activity_relevance=activity,
            popularity=popularity,
            region_type=region_type,
        )

    def score_items(
        self, items: List[ContentItem], user: UserProfile
    ) -> List[ScoredItem]:
        return [self.score_item(item, user) for item in items]

    def _is_adjacent_region(self, country1: str, country2: str) -> bool:
        regions = {
            "south_asia": ["india", "bangladesh", "pakistan", "nepal", "sri_lanka"],
            "east_asia": ["japan", "south_korea", "china", "taiwan", "mongolia"],
            "middle_east": ["iran", "turkey", "egypt", "lebanon", "israel"],
            "europe": ["france", "germany", "italy", "spain", "uk", "russia"],
            "africa": ["nigeria", "south_africa", "kenya", "ethiopia", "egypt"],
        }
        for region, countries in regions.items():
            if country1 in countries and country2 in countries:
                return True
        return False

    def _classify_region(self, item: ContentItem, user: UserProfile) -> str:
        user_country = user.origin_country.lower() if user.origin_country else ""
        item_country = item.country.lower() if item.country else ""

        if user_country and item_country == user_country:
            return "local"
        elif self._is_adjacent_region(user_country, item_country):
            return "regional_global"
        else:
            return "exploratory"

    def balance_diversity(self, scored_items: List[ScoredItem]) -> List[ScoredItem]:
        quota = settings.DIVERSITY_QUOTA
        local_min, local_max = quota["local"]
        regional_min, regional_max = quota["regional_global"]
        exploratory_min, exploratory_max = quota["exploratory"]

        local = [x for x in scored_items if x.region_type == "local"]
        regional = [x for x in scored_items if x.region_type == "regional_global"]
        exploratory = [x for x in scored_items if x.region_type == "exploratory"]

        local = sorted(local, key=lambda x: x.final_score, reverse=True)
        regional = sorted(regional, key=lambda x: x.final_score, reverse=True)
        exploratory = sorted(exploratory, key=lambda x: x.final_score, reverse=True)

        result = []
        result.extend(local[:local_max])
        result.extend(regional[:regional_max])
        result.extend(exploratory[:exploratory_max])

        remaining_slots = settings.MAX_RECOMMENDATIONS - len(result)
        if remaining_slots > 0:
            taken_local = min(len(local), local_max)
            taken_regional = min(len(regional), regional_max)
            taken_exploratory = min(len(exploratory), exploratory_max)
            result.extend(local[taken_local:min(len(local), taken_local + 2)])
            result.extend(regional[taken_regional:min(len(regional), taken_regional + 2)])
            result.extend(exploratory[taken_exploratory:min(len(exploratory), taken_exploratory + 2)])

        result = sorted(result, key=lambda x: x.final_score, reverse=True)
        return result[:settings.MAX_RECOMMENDATIONS]
