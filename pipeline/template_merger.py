"""
LLM-based template merge step.

After Drain3 produces raw templates, this module asks the LLM to identify
semantically equivalent templates and merges them in the DB.  This fixes
Drain3's over-splitting problem (minor wording variations producing
separate templates that mean the same thing).

Only unmerged, un-reviewed templates are sent to the LLM.  Merged templates
have their log_template_map references repointed to the canonical template,
their counts consolidated, and their embeddings cleared so the clusterer
re-embeds the canonical version.
"""

import json
import sqlite3

from pipeline.openai_utils import get_client, chat_completion

MERGE_BATCH_SIZE = 40

MERGE_SYSTEM_PROMPT = """You are a log template deduplication engine.

You receive a numbered list of log templates extracted by Drain3.  Templates
use placeholders like <*>, <IP>, <HEX>, <USER_ID>, etc.

Your task: identify groups of templates that are **semantically equivalent**
— they describe the same event but differ only in wording, placeholder
positions, or minor structural variations.

Rules:
- Two templates are equivalent ONLY if they describe the exact same event/action.
- Do NOT merge templates that are merely related (e.g. "login succeeded" vs "login failed").
- Do NOT merge templates from different components unless they are truly identical in meaning.
- When in doubt, do NOT merge — false negatives are better than false positives.

Respond with ONLY a JSON array of merge groups.  Each group is an array of
template numbers where the FIRST number is the canonical (best/most general)
template.  Only include groups with 2+ members.  If no merges are found,
respond with an empty array: []

Example response:
[[1, 5, 12], [3, 7]]

This means: templates 5 and 12 merge into 1; template 7 merges into 3."""


def _fetch_unmerged_templates(conn: sqlite3.Connection) -> list[dict]:
    """Get all active (not-yet-merged) templates."""
    rows = conn.execute(
        "SELECT id, template_text, count FROM templates "
        "WHERE merged_into IS NULL ORDER BY count DESC"
    ).fetchall()
    return [{"id": r[0], "text": r[1], "count": r[2]} for r in rows]


def _ask_llm_for_merges(templates: list[dict]) -> list[list[int]]:
    """Send a batch of templates to the LLM and parse merge groups.

    Returns a list of groups, where each group is a list of indices (0-based)
    into the `templates` list.  The first index in each group is the canonical.
    """
    numbered = "\n".join(
        f"{i + 1}. {t['text']}" for i, t in enumerate(templates)
    )

    client = get_client()
    messages = [
        {"role": "system", "content": MERGE_SYSTEM_PROMPT},
        {"role": "user", "content": numbered},
    ]
    raw = chat_completion(client, messages, temperature=0.0, max_tokens=1500)

    # Parse — find the JSON array in the response
    try:
        # Try to extract JSON from the response (may have markdown fencing)
        text = raw.strip()
        if "```" in text:
            start = text.index("```") + 3
            if text[start:].startswith("json"):
                start += 4
            end = text.index("```", start)
            text = text[start:end].strip()
        groups_raw = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return []

    if not isinstance(groups_raw, list):
        return []

    # Convert from 1-based (LLM) to 0-based indices, validate
    groups: list[list[int]] = []
    for g in groups_raw:
        if not isinstance(g, list) or len(g) < 2:
            continue
        indices = []
        for num in g:
            idx = int(num) - 1
            if 0 <= idx < len(templates):
                indices.append(idx)
        if len(indices) >= 2:
            groups.append(indices)

    return groups


def _apply_merges(
    conn: sqlite3.Connection,
    templates: list[dict],
    groups: list[list[int]],
) -> dict:
    """Merge templates in the DB.  For each group:
    1. Pick the canonical template (first in group — highest count)
    2. Repoint log_template_map from merged → canonical
    3. Consolidate counts and date ranges
    4. Mark merged templates with merged_into = canonical_id
    5. Clear embedding on canonical so it gets re-computed
    """
    cursor = conn.cursor()
    total_merged = 0

    for group in groups:
        canonical_idx = group[0]
        canonical = templates[canonical_idx]
        merge_targets = [templates[idx] for idx in group[1:]]

        for target in merge_targets:
            # Repoint log_template_map
            # Use OR IGNORE in case the canonical mapping already exists for a log
            cursor.execute(
                "UPDATE OR IGNORE log_template_map SET template_id = ? WHERE template_id = ?",
                (canonical["id"], target["id"]),
            )
            # Delete any remaining duplicates that couldn't be updated
            cursor.execute(
                "DELETE FROM log_template_map WHERE template_id = ?",
                (target["id"],),
            )

            # Consolidate counts and date ranges from the target
            cursor.execute("""
                UPDATE templates SET
                    count = count + (SELECT count FROM templates WHERE id = ?),
                    first_seen = MIN(first_seen, (SELECT first_seen FROM templates WHERE id = ?)),
                    last_seen = MAX(last_seen, (SELECT last_seen FROM templates WHERE id = ?))
                WHERE id = ?
            """, (target["id"], target["id"], target["id"], canonical["id"]))

            # Mark as merged
            cursor.execute(
                "UPDATE templates SET merged_into = ? WHERE id = ?",
                (canonical["id"], target["id"]),
            )
            total_merged += 1

        # Clear canonical's embedding so clusterer re-computes it
        cursor.execute(
            "UPDATE templates SET embedding = NULL WHERE id = ?",
            (canonical["id"],),
        )

    conn.commit()
    return {"templates_merged": total_merged, "merge_groups": len(groups)}


def run(conn: sqlite3.Connection) -> dict:
    templates = _fetch_unmerged_templates(conn)
    if len(templates) < 2:
        return {"templates_merged": 0, "merge_groups": 0, "batches": 0}

    all_stats = {"templates_merged": 0, "merge_groups": 0, "batches": 0}

    # Process in batches
    for start in range(0, len(templates), MERGE_BATCH_SIZE):
        batch = templates[start : start + MERGE_BATCH_SIZE]
        groups = _ask_llm_for_merges(batch)
        if groups:
            stats = _apply_merges(conn, batch, groups)
            all_stats["templates_merged"] += stats["templates_merged"]
            all_stats["merge_groups"] += stats["merge_groups"]
        all_stats["batches"] += 1

    return all_stats
