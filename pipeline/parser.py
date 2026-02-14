"""
Log template mining using Drain3.
Reads raw JSON logs, extracts templates, stores in SQLite.
"""

import json
import sqlite3
from pathlib import Path
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig
from drain3.masking import MaskingInstruction
from config import DATA_DIR, DB_PATH, DRAIN_DEPTH, DRAIN_SIM_TH


def get_drain_miner() -> TemplateMiner:
    config = TemplateMinerConfig()
    config.drain_depth = DRAIN_DEPTH
    config.drain_sim_th = DRAIN_SIM_TH
    config.drain_max_clusters = 300
    # Mask common high-cardinality patterns before Drain processes them
    config.masking_instructions = [
        MaskingInstruction(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", "<IP>"),
        MaskingInstruction(r"\b[0-9a-f]{8,}\b", "<HEX>"),
        MaskingInstruction(r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\b", "<TIMESTAMP>"),
        MaskingInstruction(r"\bjob-\d+\b", "<JOB_ID>"),
        MaskingInstruction(r"\buser_\d+\b", "<USER_ID>"),
        MaskingInstruction(r"\bcache:\w+:\d+\b", "<CACHE_KEY>"),
        MaskingInstruction(r"\bport \d+\b", "port <PORT>"),
        MaskingInstruction(r"\b0x[0-9a-f]+\b", "<CHECKSUM>"),
    ]
    return TemplateMiner(config=config)


def get_watermark(conn: sqlite3.Connection) -> str | None:
    """Return the last-ingested timestamp, or None if no prior run."""
    row = conn.execute(
        "SELECT last_ingested_ts FROM pipeline_watermark WHERE source = 'raw_logs'"
    ).fetchone()
    return row[0] if row else None


def set_watermark(conn: sqlite3.Connection, ts: str):
    """Upsert the watermark to the given timestamp."""
    from datetime import datetime as _dt
    conn.execute(
        "INSERT INTO pipeline_watermark (source, last_ingested_ts, updated_at) "
        "VALUES ('raw_logs', ?, ?) "
        "ON CONFLICT(source) DO UPDATE SET last_ingested_ts = excluded.last_ingested_ts, "
        "updated_at = excluded.updated_at",
        (ts, _dt.now().isoformat()),
    )
    conn.commit()


def load_raw_logs(data_dir: Path = DATA_DIR, after_ts: str | None = None) -> list[dict]:
    logs = []
    for json_file in sorted(data_dir.rglob("*.json")):
        with open(json_file) as f:
            file_logs = json.load(f)
            logs.extend(file_logs)
    if after_ts:
        logs = [l for l in logs if l.get("timestamp", "") > after_ts]
    return logs


def parse_logs(logs: list[dict], conn: sqlite3.Connection) -> dict:
    miner = get_drain_miner()
    cursor = conn.cursor()

    # Track template text -> template DB id
    template_cache: dict[str, int] = {}
    stats = {"total_logs": 0, "unique_templates": 0, "new_templates": 0}

    for log in logs:
        # Insert raw log
        cursor.execute(
            "INSERT INTO raw_logs (timestamp, source, level, message, raw_json) VALUES (?, ?, ?, ?, ?)",
            (log["timestamp"], log.get("source"), log.get("level"), log["message"], json.dumps(log))
        )
        log_id = cursor.lastrowid

        # Mine template
        result = miner.add_log_message(log["message"])
        template_text = result["template_mined"]
        cluster_id = result["cluster_id"]

        if template_text not in template_cache:
            # Check if template exists in DB
            row = cursor.execute(
                "SELECT id FROM templates WHERE template_text = ?", (template_text,)
            ).fetchone()

            if row:
                template_db_id = row[0]
                cursor.execute(
                    "UPDATE templates SET last_seen = ?, count = count + 1 WHERE id = ?",
                    (log["timestamp"], template_db_id)
                )
            else:
                cursor.execute(
                    "INSERT INTO templates (template_text, drain_cluster_id, first_seen, last_seen, count) "
                    "VALUES (?, ?, ?, ?, 1)",
                    (template_text, cluster_id, log["timestamp"], log["timestamp"])
                )
                template_db_id = cursor.lastrowid
                stats["new_templates"] += 1

            template_cache[template_text] = template_db_id
        else:
            template_db_id = template_cache[template_text]
            cursor.execute(
                "UPDATE templates SET last_seen = ?, count = count + 1 WHERE id = ?",
                (log["timestamp"], template_db_id)
            )

        # Map log to template
        cursor.execute(
            "INSERT INTO log_template_map (log_id, template_id) VALUES (?, ?)",
            (log_id, template_db_id)
        )
        stats["total_logs"] += 1

    conn.commit()
    stats["unique_templates"] = len(template_cache)
    return stats


def run(conn: sqlite3.Connection, fresh: bool = False) -> dict:
    watermark = None if fresh else get_watermark(conn)
    logs = load_raw_logs(after_ts=watermark)
    if not logs:
        msg = "No new logs found since last run." if watermark else "No raw logs found. Run mock_generator.py first."
        print(msg)
        return {"total_logs": 0, "unique_templates": 0, "new_templates": 0, "incremental": watermark is not None}
    stats = parse_logs(logs, conn)
    # Update watermark to the max timestamp we just ingested
    max_ts = max(l["timestamp"] for l in logs)
    set_watermark(conn, max_ts)
    stats["incremental"] = watermark is not None
    return stats
