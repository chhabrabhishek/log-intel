import sqlite3
from config import DB_PATH


def create_tables(conn: sqlite3.Connection):
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS raw_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            source TEXT,
            level TEXT,
            message TEXT NOT NULL,
            raw_json TEXT
        );

        CREATE TABLE IF NOT EXISTS templates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            template_text TEXT NOT NULL UNIQUE,
            drain_cluster_id INTEGER,
            first_seen TEXT,
            last_seen TEXT,
            count INTEGER DEFAULT 0,
            embedding BLOB,
            merged_into INTEGER,  -- points to canonical template id if merged
            FOREIGN KEY (merged_into) REFERENCES templates(id)
        );

        CREATE TABLE IF NOT EXISTS log_template_map (
            log_id INTEGER NOT NULL,
            template_id INTEGER NOT NULL,
            PRIMARY KEY (log_id, template_id),
            FOREIGN KEY (log_id) REFERENCES raw_logs(id),
            FOREIGN KEY (template_id) REFERENCES templates(id)
        );

        CREATE TABLE IF NOT EXISTS clusters (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            description TEXT,
            template_ids TEXT,  -- JSON array of template IDs
            embedding_centroid BLOB
        );

        CREATE TABLE IF NOT EXISTS anomalies (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            detected_at TEXT NOT NULL,
            type TEXT NOT NULL,  -- volume | new_template | frequency
            severity TEXT NOT NULL,  -- low | medium | high
            template_id INTEGER,
            cluster_id INTEGER,
            details TEXT,  -- JSON with extra context
            FOREIGN KEY (template_id) REFERENCES templates(id),
            FOREIGN KEY (cluster_id) REFERENCES clusters(id)
        );

        CREATE TABLE IF NOT EXISTS daily_summaries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT NOT NULL UNIQUE,
            summary_text TEXT NOT NULL,
            top_errors TEXT,  -- JSON
            anomaly_count INTEGER DEFAULT 0,
            generated_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_raw_logs_timestamp ON raw_logs(timestamp);
        CREATE INDEX IF NOT EXISTS idx_raw_logs_level ON raw_logs(level);
        CREATE INDEX IF NOT EXISTS idx_templates_drain_cluster ON templates(drain_cluster_id);
        CREATE INDEX IF NOT EXISTS idx_anomalies_type ON anomalies(type);
        CREATE INDEX IF NOT EXISTS idx_anomalies_detected ON anomalies(detected_at);

        CREATE TABLE IF NOT EXISTS daily_stats (
            date TEXT NOT NULL,
            template_id INTEGER NOT NULL,
            log_count INTEGER DEFAULT 0,
            error_count INTEGER DEFAULT 0,
            PRIMARY KEY (date, template_id),
            FOREIGN KEY (template_id) REFERENCES templates(id)
        );

        CREATE INDEX IF NOT EXISTS idx_daily_stats_date ON daily_stats(date);

        CREATE TABLE IF NOT EXISTS anomaly_correlations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            detected_at TEXT NOT NULL,
            anomaly_ids TEXT NOT NULL,   -- JSON array of anomaly IDs in this group
            link_type TEXT NOT NULL,     -- time_proximity | same_cluster | time_and_cluster
            details TEXT NOT NULL        -- JSON with explanation
        );

        CREATE INDEX IF NOT EXISTS idx_anomaly_corr_detected ON anomaly_correlations(detected_at);

        CREATE TABLE IF NOT EXISTS pipeline_watermark (
            source TEXT PRIMARY KEY,
            last_ingested_ts TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
    """)


def _migrate(conn: sqlite3.Connection):
    """Add columns/tables that may be missing from older databases."""
    existing = {
        row[1]
        for row in conn.execute("PRAGMA table_info(templates)").fetchall()
    }
    if "embedding" not in existing:
        conn.execute("ALTER TABLE templates ADD COLUMN embedding BLOB")
    if "merged_into" not in existing:
        conn.execute("ALTER TABLE templates ADD COLUMN merged_into INTEGER REFERENCES templates(id)")


def init_db():
    conn = sqlite3.connect(str(DB_PATH))
    create_tables(conn)
    _migrate(conn)
    conn.commit()
    conn.close()
    print(f"Database initialized at {DB_PATH}")


if __name__ == "__main__":
    init_db()
