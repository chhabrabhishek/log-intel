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
            count INTEGER DEFAULT 0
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
    """)


def init_db():
    conn = sqlite3.connect(str(DB_PATH))
    create_tables(conn)
    conn.commit()
    conn.close()
    print(f"Database initialized at {DB_PATH}")


if __name__ == "__main__":
    init_db()
