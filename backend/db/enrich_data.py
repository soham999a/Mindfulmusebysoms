#!/usr/bin/env python3
import os
import sys
import csv
import json
import time
import argparse
import uuid
from datetime import datetime

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.types import ContentItem, ContentType
from core.config import settings
from embeddings.embedder import Embedder

CSV_OUT = os.path.join(os.path.dirname(__file__), "..", "..", "knowledge_base")


class TMDBClient:
    BASE_URL = "https://api.themoviedb.org/3"

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.client = httpx.AsyncClient(timeout=30.0)

    async def search_movie(self, title: str, year: str = "") -> dict:
        if not self.api_key:
            return {}
        params = {"query": title, "api_key": self.api_key}
        if year:
            params["year"] = year
        try:
            r = await self.client.get(f"{self.BASE_URL}/search/movie", params=params)
            r.raise_for_status()
            data = r.json()
            results = data.get("results", [])
            return results[0] if results else {}
        except Exception as e:
            print(f"TMDB error for '{title}': {e}")
            return {}

    async def get_movie_details(self, tmdb_id: int) -> dict:
        if not self.api_key:
            return {}
        try:
            r = await self.client.get(
                f"{self.BASE_URL}/movie/{tmdb_id}",
                params={"api_key": self.api_key},
            )
            r.raise_for_status()
            return r.json()
        except Exception as e:
            print(f"TMDB details error: {e}")
            return {}

    async def close(self):
        await self.client.aclose()


class MusicBrainzClient:
    BASE_URL = "https://musicbrainz.org/ws/2"

    def __init__(self, user_agent: str):
        self.user_agent = user_agent
        self.client = httpx.AsyncClient(timeout=30.0, headers={"User-Agent": user_agent})

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    async def search_recording(self, title: str, creator: str = "") -> dict:
        query = f'recording:"{title}"'
        if creator:
            query += f' AND artist:"{creator}"'
        try:
            r = await self.client.get(
                f"{self.BASE_URL}/recording/",
                params={"query": query, "fmt": "json", "limit": 1},
            )
            r.raise_for_status()
            data = r.json()
            recordings = data.get("recordings", [])
            return recordings[0] if recordings else {}
        except Exception as e:
            print(f"MusicBrainz error for '{title}': {e}")
            return {}

    async def close(self):
        await self.client.aclose()


class OpenLibraryClient:
    BASE_URL = "https://openlibrary.org"

    def __init__(self):
        self.client = httpx.AsyncClient(timeout=30.0)

    async def search_book(self, title: str) -> dict:
        try:
            r = await self.client.get(
                f"{self.BASE_URL}/search.json",
                params={"title": title, "limit": 1},
            )
            r.raise_for_status()
            data = r.json()
            docs = data.get("docs", [])
            return docs[0] if docs else {}
        except Exception as e:
            print(f"OpenLibrary error for '{title}': {e}")
            return {}

    async def close(self):
        await self.client.aclose()


async def enrich_movie(row: dict, tmdb: TMDBClient) -> dict:
    title = row.get("title", "")
    year = row.get("year", "")
    details = await tmdb.search_movie(title, str(year))

    if not details:
        return row

    tmdb_id = details.get("id")
    if tmdb_id:
        full = await tmdb.get_movie_details(tmdb_id)
    else:
        full = details

    row["external_ids"] = {"tmdb": str(tmdb_id)} if tmdb_id else {}
    row["cover_image_url"] = (
        f"https://image.tmdb.org/t/p/w500{full.get('poster_path', '')}"
        if full.get("poster_path")
        else ""
    )
    if not row.get("description") and full.get("overview"):
        row["description"] = full["overview"]
    if not row.get("language") and full.get("original_language"):
        row["language"] = full["original_language"]
    if not row.get("country") and full.get("production_countries"):
        row["country"] = full["production_countries"][0].get("name", "")

    return row


async def enrich_music(row: dict, mb: MusicBrainzClient) -> dict:
    title = row.get("title", "")
    creator = row.get("creator", "")
    details = await mb.search_recording(title, creator)

    if not details:
        return row

    row["external_ids"] = {"mbid": details.get("id", "")}
    if not row.get("year") and details.get("first-release-date"):
        try:
            row["year"] = int(details["first-release-date"][:4])
        except (ValueError, IndexError):
            pass
    tags = details.get("tags", [])
    if tags and not row.get("mood_tags"):
        row["mood_tags"] = [t["name"] for t in tags[:5]]

    return row


async def enrich_book(row: dict, ol: OpenLibraryClient) -> dict:
    title = row.get("title", "")
    details = await ol.search_book(title)

    if not details:
        return row

    row["external_ids"] = {"openlibrary": details.get("key", "")}
    if not row.get("cover_image_url"):
        cover_i = details.get("cover_i")
        if cover_i:
            row["cover_image_url"] = f"https://covers.openlibrary.org/b/id/{cover_i}-L.jpg"
    if not row.get("description"):
        desc = details.get("first_sentence")
        if desc:
            row["description"] = desc if isinstance(desc, str) else desc.get("value", "")

    return row


async def enrich_csv_file(
    input_path: str,
    content_type: str,
    output_path: str,
    tmdb_key: str = "",
    batch_size: int = 20,
):
    if not os.path.exists(input_path):
        print(f"Input CSV not found: {input_path}")
        return

    tmdb = TMDBClient(tmdb_key) if tmdb_key else None
    mb = MusicBrainzClient(settings.MUSIC_BRAINZ_APP_NAME)
    ol = OpenLibraryClient()

    rows = []
    with open(input_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    print(f"Processing {len(rows)} {content_type} items...")

    enriched = []
    for i in range(0, len(rows), batch_size):
        batch = rows[i : i + batch_size]
        tasks = []

        for row in batch:
            if content_type == "movie":
                task = enrich_movie(row, tmdb)
            elif content_type == "music":
                task = enrich_music(row, mb)
            else:
                task = enrich_book(row, ol)
            tasks.append(task)

        results = await asyncio.gather(*tasks, return_exceptions=True)
        for result in results:
            if isinstance(result, Exception):
                print(f"Enrichment error: {result}")
            else:
                enriched.append(result)

        print(f"Enriched {min(i + batch_size, len(rows))}/{len(rows)}")
        await asyncio.sleep(1)

    if tmdb:
        await tmdb.close()
    await mb.close()
    await ol.close()

    fieldnames = list(enriched[0].keys()) if enriched else []
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(enriched)

    print(f"Saved enriched data to {output_path}")


if __name__ == "__main__":
    import asyncio

    parser = argparse.ArgumentParser(description="Enrich MindMuse seed data via free APIs")
    parser.add_argument("--content-type", choices=["movie", "music", "book"], required=True)
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--tmdb-key", type=str, default="")
    parser.add_argument("--batch-size", type=int, default=20)
    args = parser.parse_args()

    asyncio.run(
        enrich_csv_file(
            args.input,
            args.content_type,
            args.output,
            args.tmdb_key,
            args.batch_size,
        )
    )
