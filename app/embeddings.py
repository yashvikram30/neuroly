import math
import time

import httpx

from app.db import Settings

BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
MODEL = "gemini-embedding-001"
DIMENSIONS = 768  # must match vector(768) in schema.sql
BATCH_SIZE = 50
MAX_RETRIES = 5


def normalize(vec: list[float]) -> list[float]:
    """Scale to length 1 (Gemini does not do this for reduced dimensions)."""
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm else vec


class GeminiEmbedder:
    def __init__(self, api_key: str | None = None, client: httpx.Client | None = None):
        self.api_key = api_key or Settings().gemini_api_key
        self.client = client or httpx.Client(timeout=30)

    def _post_batch(self, texts: list[str], task_type: str) -> list[list[float]]:
        body = {
            "requests": [
                {
                    "model": f"models/{MODEL}",
                    "content": {"parts": [{"text": t}]},
                    "taskType": task_type,
                    "outputDimensionality": DIMENSIONS,
                }
                for t in texts
            ]
        }
        for attempt in range(MAX_RETRIES):
            r = self.client.post(
                f"{BASE_URL}/models/{MODEL}:batchEmbedContents",
                headers={"x-goog-api-key": self.api_key},
                json=body,
            )
            if r.status_code in (429, 503) and attempt < MAX_RETRIES - 1:
                time.sleep(2**attempt)  # 1s, 2s, 4s, 8s
                continue
            r.raise_for_status()
            return [normalize(e["values"]) for e in r.json()["embeddings"]]
        raise RuntimeError("unreachable")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), BATCH_SIZE):
            out.extend(
                self._post_batch(texts[i : i + BATCH_SIZE], "RETRIEVAL_DOCUMENT")
            )
        return out

    def embed_query(self, text: str) -> list[float]:
        return self._post_batch([text], "RETRIEVAL_QUERY")[0]
