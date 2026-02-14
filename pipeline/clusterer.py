"""
Semantic clustering of log templates using Ollama embeddings + HDBSCAN.
Groups similar templates together. Fully offline — no API calls to cloud services.

Embeddings are persisted in the templates table so only new/changed templates
need to be embedded on subsequent runs.  Ollama calls are parallelised with
a thread pool for throughput.
"""

import json
import re
import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests
from hdbscan import HDBSCAN

from config import HDBSCAN_MIN_CLUSTER_SIZE, HDBSCAN_MIN_SAMPLES, OLLAMA_BASE_URL

EMBED_MODEL = "snowflake-arctic-embed2"
EMBED_BATCH_WORKERS = 8


def fetch_templates(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute(
        "SELECT id, template_text, count, embedding FROM templates "
        "WHERE merged_into IS NULL ORDER BY count DESC"
    ).fetchall()
    return [{"id": r[0], "text": r[1], "count": r[2], "embedding": r[3]} for r in rows]


def _embed_single(text: str) -> list[float]:
    """Call Ollama embedding endpoint for a single text."""
    r = requests.post(
        f"{OLLAMA_BASE_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["embedding"]


def get_embeddings(
    templates: list[dict], conn: sqlite3.Connection
) -> np.ndarray:
    """Return an (N, dim) embedding matrix.

    Cached embeddings are loaded from the DB; only templates with
    embedding=NULL are sent to Ollama, in parallel via a thread pool.
    """
    n = len(templates)
    dim: int | None = None
    embeddings: list[np.ndarray | None] = [None] * n

    # 1. Load cached embeddings
    need_embed: list[int] = []  # indices into `templates` that need embedding
    for i, t in enumerate(templates):
        if t["embedding"] is not None:
            vec = np.frombuffer(t["embedding"], dtype=np.float32)
            embeddings[i] = vec
            if dim is None:
                dim = len(vec)
        else:
            need_embed.append(i)

    if not need_embed:
        return np.array(embeddings, dtype=np.float32)

    # 2. Embed missing templates in parallel
    new_vectors: dict[int, np.ndarray] = {}

    def _worker(idx: int) -> tuple[int, np.ndarray]:
        vec = _embed_single(templates[idx]["text"])
        return idx, np.array(vec, dtype=np.float32)

    with ThreadPoolExecutor(max_workers=EMBED_BATCH_WORKERS) as pool:
        futures = {pool.submit(_worker, i): i for i in need_embed}
        for fut in as_completed(futures):
            idx, vec = fut.result()
            new_vectors[idx] = vec
            embeddings[idx] = vec
            if dim is None:
                dim = len(vec)

    # 3. Persist new embeddings to DB
    cursor = conn.cursor()
    for idx, vec in new_vectors.items():
        cursor.execute(
            "UPDATE templates SET embedding = ? WHERE id = ?",
            (vec.tobytes(), templates[idx]["id"]),
        )
    conn.commit()

    return np.array(embeddings, dtype=np.float32)


def cluster_embeddings(embeddings: np.ndarray) -> np.ndarray:
    clusterer = HDBSCAN(
        min_cluster_size=HDBSCAN_MIN_CLUSTER_SIZE,
        min_samples=HDBSCAN_MIN_SAMPLES,
        metric="euclidean",
    )
    labels = clusterer.fit_predict(embeddings)
    return labels


# Words to ignore when generating cluster names from templates
_STOP_WORDS = {
    "the",
    "a",
    "an",
    "in",
    "on",
    "for",
    "to",
    "from",
    "with",
    "after",
    "is",
    "was",
    "are",
    "of",
    "and",
    "or",
    "not",
    "by",
    "at",
    "has",
}


def generate_cluster_name(template_texts: list[str]) -> tuple[str, str]:
    """Derive a cluster name from the most common meaningful words in member templates."""
    words = []
    for text in template_texts:
        # Strip Drain3 placeholders like <*>, <IP>, etc.
        cleaned = re.sub(r"<[^>]*>", "", text)
        tokens = re.findall(r"[A-Za-z]{3,}", cleaned)
        words.extend(t.lower() for t in tokens if t.lower() not in _STOP_WORDS)

    if not words:
        return "Misc", f"{len(template_texts)} templates"

    top = Counter(words).most_common(4)
    name = " ".join(w.capitalize() for w, _ in top[:3])
    description = (
        f"{len(template_texts)} templates related to: {', '.join(w for w, _ in top)}"
    )
    return name, description


def run(conn: sqlite3.Connection) -> dict:
    templates = fetch_templates(conn)
    if not templates:
        return {"clusters_formed": 0}

    # Get embeddings (cached + newly computed)
    embeddings_array = get_embeddings(templates, conn)

    cached = sum(1 for t in templates if t["embedding"] is not None)
    newly_embedded = len(templates) - cached

    # Cluster
    if len(templates) < HDBSCAN_MIN_CLUSTER_SIZE:
        labels = np.zeros(len(templates), dtype=int)
    else:
        labels = cluster_embeddings(embeddings_array)

    # Group templates by cluster label
    cluster_groups: dict[int, list] = {}
    for i, label in enumerate(labels):
        label = int(label)
        if label not in cluster_groups:
            cluster_groups[label] = []
        cluster_groups[label].append(i)

    # Store clusters
    cursor = conn.cursor()
    cursor.execute("DELETE FROM clusters")

    stats = {"clusters_formed": 0, "noise_templates": 0,
             "templates_embedded": newly_embedded, "templates_cached": cached}

    for label, indices in cluster_groups.items():
        template_ids = [templates[i]["id"] for i in indices]
        member_texts = [templates[i]["text"] for i in indices]

        # Compute centroid
        member_embeddings = embeddings_array[indices]
        centroid = member_embeddings.mean(axis=0)

        if label == -1:
            name = "Unclustered"
            description = (
                f"{len(indices)} templates that did not fit into any semantic group"
            )
            stats["noise_templates"] = len(indices)
        else:
            name, description = generate_cluster_name(member_texts)
            stats["clusters_formed"] += 1

        cursor.execute(
            "INSERT INTO clusters (name, description, template_ids, embedding_centroid) VALUES (?, ?, ?, ?)",
            (name, description, json.dumps(template_ids), centroid.tobytes()),
        )

    conn.commit()
    return stats
