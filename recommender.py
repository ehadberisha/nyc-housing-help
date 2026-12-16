"""Load housing resources and rank them with TF-IDF and cosine similarity."""
from __future__ import annotations

import csv
from dataclasses import dataclass, fields
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "resources.csv"
MIN_SCORE = 0.10  # Kept after comparing 0.05, 0.10 and 0.15.
MAX_QUERY_LENGTH = 2000
# Generic housing words do not help distinguish one resource from another.
HOUSING_STOP_WORDS = {
    "apartment", "apartments", "building", "buildings", "home", "homes",
    "housing", "rental", "rentals", "residential", "nyc", "tenant", "tenants",
    "problem", "problems", "issue", "issues", "help", "page", "pages",
    "resource", "resources",
}
ALLOWED_HOSTS = {"www.nyc.gov", "nyc.gov", "portal.311.nyc.gov"}


@dataclass(frozen=True)
class Resource:
    resource_id: str
    title: str
    category: str
    publisher: str
    description: str
    search_phrases: str
    official_url: str
    next_step: str
    audience_note: str
    source_sections: str
    reviewed_on: str

    @property
    def searchable_text(self) -> str:
        # Index the topic text, not the repeated contact instructions.
        return " ".join((self.title, self.category, self.description, self.search_phrases))


@dataclass(frozen=True)
class Match:
    resource: Resource
    score: float
    matched_terms: tuple[str, ...]


@dataclass(frozen=True)
class SearchResult:
    query: str
    status: str  # "empty", "no_match", or "ok"
    matches: tuple[Match, ...]


def load_resources(path: str | Path = DEFAULT_DATA) -> list[Resource]:
    path = Path(path)
    required = {f.name for f in fields(Resource)}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not required.issubset(reader.fieldnames or []):
            missing = required - set(reader.fieldnames or [])
            raise ValueError(f"Resource CSV is missing columns: {', '.join(sorted(missing))}")
        resources = []
        for line, row in enumerate(reader, start=2):
            if not any(row.values()):
                continue
            cleaned = {key: (row.get(key) or "").strip() for key in required}
            if any(not value for value in cleaned.values()):
                raise ValueError(f"Resource CSV row {line} contains a missing value.")
            url = urlparse(cleaned["official_url"])
            if (url.scheme != "https" or url.hostname not in ALLOWED_HOSTS
                    or url.username or url.password):
                raise ValueError(f"Resource CSV row {line} must link to an allowed official HTTPS page.")
            resources.append(Resource(**cleaned))
    if not resources:
        raise ValueError("Resource collection is empty.")
    if len({r.resource_id for r in resources}) != len(resources):
        raise ValueError("Resource IDs must be unique.")
    if len({r.official_url for r in resources}) != len(resources):
        raise ValueError("Official resource URLs must be unique.")
    return resources


class HousingRecommender:
    def __init__(self, resources: list[Resource], min_score: float = MIN_SCORE):
        """Build the index from resource text only."""
        if not resources:
            raise ValueError("At least one resource is required.")
        if not 0 <= min_score <= 1:
            raise ValueError("min_score must be between 0 and 1.")
        self.resources = tuple(resources)
        self.min_score = min_score
        # Keep words such as "no" and "not", although word matching cannot interpret them reliably.
        stop_words = sorted((ENGLISH_STOP_WORDS | HOUSING_STOP_WORDS) - {"no", "not", "never", "without"})
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            stop_words=stop_words,
            ngram_range=(1, 2),
            sublinear_tf=True,
            norm="l2",
        )
        documents = [resource.searchable_text for resource in resources]
        self.resource_matrix = self.vectorizer.fit_transform(documents)
        self.feature_names = self.vectorizer.get_feature_names_out()

    @classmethod
    def from_csv(cls, path: str | Path = DEFAULT_DATA) -> "HousingRecommender":
        return cls(load_resources(path))

    def recommend(self, query: str, top_k: int = 3) -> SearchResult:
        """Transform a description, score all resources, and keep the best matches."""
        if not isinstance(query, str):
            raise TypeError("query must be text.")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= 20:
            raise ValueError("top_k must be an integer from 1 to 20.")
        query = query.strip()
        if len(query) > MAX_QUERY_LENGTH:
            raise ValueError(f"Please use {MAX_QUERY_LENGTH} characters or fewer.")
        if not query:
            return SearchResult(query, "empty", ())
        # Use the existing vocabulary and IDF weights; do not refit on the query.
        query_vector = self.vectorizer.transform([query])
        if query_vector.nnz == 0:
            return SearchResult(query, "no_match", ())
        scores = cosine_similarity(query_vector, self.resource_matrix).ravel()
        # Sort highest scores first; equal scores keep their CSV order.
        ranking = np.argsort(-scores, kind="stable")
        matches = []
        for index in ranking:
            score = float(scores[index])
            if score < self.min_score or score <= 0:
                continue
            matches.append(Match(
                resource=self.resources[index],
                score=score,
                matched_terms=self.shared_terms(query_vector, index),
            ))
            if len(matches) == top_k:
                break
        return SearchResult(query, "ok" if matches else "no_match", tuple(matches))

    def shared_terms(self, query_vector, resource_index: int) -> tuple[str, ...]:
        """Show the overlapping terms that contribute most to the score."""
        overlap = query_vector.multiply(self.resource_matrix[resource_index]).tocsr()
        terms = sorted(
            zip(overlap.indices, overlap.data),
            key=lambda item: (-item[1], str(self.feature_names[item[0]])),
        )
        return tuple(str(self.feature_names[index]) for index, _ in terms[:5])
