from pydantic_settings import BaseSettings
from typing import List
import os


class Settings(BaseSettings):
    APP_NAME: str = "MindMuse API"
    DEBUG: bool = True

    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")

    FAISS_INDEX_PATH: str = os.getenv("FAISS_INDEX_PATH", "C:\\Users\\dasso\\Desktop\\mindfulmusicbysomandsom\\mindful-muse-finder\\backend\\db\\faiss_index.bin")
    ITEMS_METADATA_PATH: str = os.getenv("ITEMS_METADATA_PATH", "C:\\Users\\dasso\\Desktop\\mindfulmusicbysomandsom\\mindful-muse-finder\\backend\\db\\items_metadata.json")

    SUPABASE_URL: str = os.getenv("SUPABASE_URL", "")
    SUPABASE_KEY: str = os.getenv("SUPABASE_KEY", "")

    TMDB_API_KEY: str = os.getenv("TMDB_API_KEY", "")
    MUSIC_BRAINZ_APP_NAME: str = os.getenv("MUSIC_BRAINZ_APP_NAME", "MindMuse/1.0")

    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/gte-small")
    EMBEDDING_DIM: int = 384

    MAX_RECOMMENDATIONS: int = 20
    TOP_CANDIDATES: int = 100

    WEIGHTS: dict = {
        "cultural_proximity": 0.30,
        "cognitive_value": 0.30,
        "activity_relevance": 0.25,
        "popularity": 0.15,
    }

    SCORING_ADJUSTMENTS: dict = {
        "novelty_bonus": 0.10,
        "overexposure_penalty": -0.15,
        "regional_balance_boost": 0.05,
        "language_affinity_boost": 0.05,
    }

    DIVERSITY_QUOTA: dict = {
        "local": [6, 8],
        "regional_global": [6, 8],
        "exploratory": [4, 6],
    }

    GEMINI_MODEL: str = "gemini-2.0-flash"

    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()
