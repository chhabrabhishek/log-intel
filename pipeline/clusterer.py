"""
Semantic clustering of log templates using local sentence-transformers + HDBSCAN.
Groups similar templates together. Fully offline — no API calls.
"""

import json
import re
import sqlite3
from collections import Counter
import numpy as np
from sentence_transformers import SentenceTransformer
from hdbscan import HDBSCAN
from config import HDBSCAN_MIN_CLUSTER_SIZE, HDBSCAN_MIN_SAMPLES

# Lightweight model, ~80MB, runs on CPU
_MODEL_NAME = "all-MiniLM-L6-v2"


def fetch_templates(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute("SELECT id, template_text, count FROM templates ORDER BY count DESC").fetchall()
    return [{"id": r[0], "text": r[1], "count": r[2]} for r in rows]


def get_embeddings(model: SentenceTransformer, texts: list[str]) -> np.ndarray:
    return model.encode(texts, show_progress_bar=False, convert_to_numpy=True)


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
    "the", "a", "an", "in", "on", "for", "to", "from", "with", "after",
    "is", "was", "are", "of", "and", "or", "not", "by", "at", "has",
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
    description = f"{len(template_texts)} templates related to: {', '.join(w for w, _ in top)}"
    return name, description


def run(conn: sqlite3.Connection) -> dict:
    templates = fetch_templates(conn)
    if not templates:
        return {"clusters_formed": 0}

    # Load local model
    model = SentenceTransformer(_MODEL_NAME)

    # Get embeddings for all templates
    texts = [t["text"] for t in templates]
    embeddings_array = get_embeddings(model, texts)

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

    stats = {"clusters_formed": 0, "noise_templates": 0}

    for label, indices in cluster_groups.items():
        template_ids = [templates[i]["id"] for i in indices]
        member_texts = [templates[i]["text"] for i in indices]

        # Compute centroid
        member_embeddings = embeddings_array[indices]
        centroid = member_embeddings.mean(axis=0)

        if label == -1:
            name = "Unclustered"
            description = f"{len(indices)} templates that did not fit into any semantic group"
            stats["noise_templates"] = len(indices)
        else:
            name, description = generate_cluster_name(member_texts)
            stats["clusters_formed"] += 1

        cursor.execute(
            "INSERT INTO clusters (name, description, template_ids, embedding_centroid) VALUES (?, ?, ?, ?)",
            (name, description, json.dumps(template_ids), centroid.tobytes())
        )

    conn.commit()
    return stats
