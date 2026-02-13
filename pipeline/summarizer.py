"""
Daily log summary generation using Ollama (local LLM).
Queries processed data from SQLite and generates a natural language summary.
"""

import json
import sqlite3
from datetime import datetime
from pipeline.openai_utils import get_client, chat_completion


def gather_summary_data(conn: sqlite3.Connection, today: str) -> dict:
    """Collect all relevant stats for the daily summary."""

    # Total log counts by level
    level_counts = dict(conn.execute("""
        SELECT level, COUNT(*) FROM raw_logs
        WHERE timestamp LIKE ? GROUP BY level ORDER BY COUNT(*) DESC
    """, (f"{today}%",)).fetchall())

    # Top 10 templates by count today
    top_templates = conn.execute("""
        SELECT t.template_text, COUNT(*) as cnt, t.id
        FROM raw_logs r
        JOIN log_template_map m ON r.id = m.log_id
        JOIN templates t ON m.template_id = t.id
        WHERE r.timestamp LIKE ?
        GROUP BY t.id ORDER BY cnt DESC LIMIT 10
    """, (f"{today}%",)).fetchall()

    # Top error templates specifically
    top_errors = conn.execute("""
        SELECT t.template_text, COUNT(*) as cnt
        FROM raw_logs r
        JOIN log_template_map m ON r.id = m.log_id
        JOIN templates t ON m.template_id = t.id
        WHERE r.timestamp LIKE ? AND r.level = 'ERROR'
        GROUP BY t.id ORDER BY cnt DESC LIMIT 10
    """, (f"{today}%",)).fetchall()

    # Clusters
    clusters = conn.execute(
        "SELECT name, description, template_ids FROM clusters"
    ).fetchall()

    # Anomalies
    anomalies = conn.execute(
        "SELECT type, severity, details FROM anomalies WHERE detected_at LIKE ?",
        (f"{today}%",)
    ).fetchall()

    # Hourly distribution
    hourly = conn.execute("""
        SELECT CAST(strftime('%H', timestamp) AS INTEGER) AS hour, COUNT(*)
        FROM raw_logs WHERE timestamp LIKE ?
        GROUP BY hour ORDER BY hour
    """, (f"{today}%",)).fetchall()

    return {
        "date": today,
        "level_counts": level_counts,
        "top_templates": [{"template": t[0], "count": t[1]} for t in top_templates],
        "top_errors": [{"template": t[0], "count": t[1]} for t in top_errors],
        "clusters": [{"name": c[0], "description": c[1], "template_count": len(json.loads(c[2]))} for c in clusters],
        "anomalies": [{"type": a[0], "severity": a[1], "details": json.loads(a[2])} for a in anomalies],
        "hourly_distribution": {str(h[0]): h[1] for h in hourly},
        "total_logs": sum(h[1] for h in hourly),
    }


SUMMARY_SYSTEM_PROMPT = """You are an operations intelligence analyst. Given processed log data for a day, write a concise but thorough daily operations summary.

Structure your summary as:
1. **Overview**: One-paragraph executive summary of the day's health
2. **Key Metrics**: Total logs, error rate, peak hours
3. **Top Issues**: The most impactful error patterns with counts
4. **Anomalies Detected**: List each anomaly with severity and explanation
5. **Clusters**: Notable log groups and what they represent
6. **Recommendations**: 2-3 actionable items based on the data

Keep it professional and actionable. Use specific numbers. Flag anything that needs immediate attention."""


def generate_summary(conn: sqlite3.Connection, today: str) -> str:
    data = gather_summary_data(conn, today)
    client = get_client()

    messages = [
        {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
        {"role": "user", "content": f"Here is the processed log data for {today}:\n\n{json.dumps(data, indent=2)}"},
    ]
    return chat_completion(client, messages, temperature=0.4, max_tokens=2000)


def run(conn: sqlite3.Connection) -> dict:
    today = datetime.now().strftime("%Y-%m-%d")
    now = datetime.now().isoformat()

    summary_text = generate_summary(conn, today)

    # Get top errors for storage
    top_errors = conn.execute("""
        SELECT t.template_text, COUNT(*) as cnt
        FROM raw_logs r
        JOIN log_template_map m ON r.id = m.log_id
        JOIN templates t ON m.template_id = t.id
        WHERE r.timestamp LIKE ? AND r.level = 'ERROR'
        GROUP BY t.id ORDER BY cnt DESC LIMIT 5
    """, (f"{today}%",)).fetchall()

    anomaly_count = conn.execute(
        "SELECT COUNT(*) FROM anomalies WHERE detected_at LIKE ?", (f"{today}%",)
    ).fetchone()[0]

    # Store summary
    cursor = conn.cursor()
    cursor.execute(
        "INSERT OR REPLACE INTO daily_summaries (date, summary_text, top_errors, anomaly_count, generated_at) "
        "VALUES (?, ?, ?, ?, ?)",
        (today, summary_text, json.dumps([{"template": t[0], "count": t[1]} for t in top_errors]),
         anomaly_count, now)
    )
    conn.commit()

    return {"date": today, "summary_length": len(summary_text), "anomaly_count": anomaly_count}
