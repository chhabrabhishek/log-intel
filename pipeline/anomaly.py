"""
Anomaly detection on parsed log data.
Three methods: volume spikes, new template detection, frequency shifts.
"""

import json
import sqlite3
from datetime import datetime, timedelta
import numpy as np
from config import ANOMALY_ZSCORE_THRESHOLD, ANOMALY_FREQUENCY_SHIFT_RATIO


def detect_volume_spikes(conn: sqlite3.Connection, today: str) -> list[dict]:
    """Flag templates where any hourly count is > mean + Z*stddev across all hours."""
    anomalies = []

    # Get hourly counts per template for today
    rows = conn.execute("""
        SELECT t.id, t.template_text,
               CAST(strftime('%H', r.timestamp) AS INTEGER) AS hour,
               COUNT(*) AS cnt
        FROM raw_logs r
        JOIN log_template_map m ON r.id = m.log_id
        JOIN templates t ON m.template_id = t.id
        WHERE r.timestamp LIKE ?
        GROUP BY t.id, hour
    """, (f"{today}%",)).fetchall()

    # Group by template
    template_hourly: dict[int, dict] = {}
    template_names: dict[int, str] = {}
    for tid, ttext, hour, cnt in rows:
        if tid not in template_hourly:
            template_hourly[tid] = {}
            template_names[tid] = ttext
        template_hourly[tid][hour] = cnt

    for tid, hourly in template_hourly.items():
        counts = np.array([hourly.get(h, 0) for h in range(24)])
        if counts.sum() < 5:
            continue  # skip very rare templates
        mean = counts.mean()
        std = counts.std()
        if std == 0:
            continue

        for hour in range(24):
            val = counts[hour]
            zscore = (val - mean) / std
            if zscore > ANOMALY_ZSCORE_THRESHOLD:
                severity = "high" if zscore > 5 else "medium"
                anomalies.append({
                    "type": "volume",
                    "severity": severity,
                    "template_id": tid,
                    "details": json.dumps({
                        "template": template_names[tid],
                        "hour": hour,
                        "count": int(val),
                        "mean": round(float(mean), 2),
                        "std": round(float(std), 2),
                        "zscore": round(float(zscore), 2),
                    }),
                })

    return anomalies


def detect_new_templates(conn: sqlite3.Connection, today: str) -> list[dict]:
    """Flag templates whose first_seen is today."""
    anomalies = []
    rows = conn.execute(
        "SELECT id, template_text, count FROM templates WHERE first_seen LIKE ?",
        (f"{today}%",)
    ).fetchall()

    for tid, ttext, count in rows:
        # All templates are new on first run with mock data, so only flag
        # truly unusual ones (low count = just appeared)
        severity = "medium" if count > 5 else "low"
        anomalies.append({
            "type": "new_template",
            "severity": severity,
            "template_id": tid,
            "details": json.dumps({
                "template": ttext,
                "count": count,
                "note": "Template first seen today",
            }),
        })

    return anomalies


def detect_frequency_shifts(conn: sqlite3.Connection, today: str) -> list[dict]:
    """
    Compare today's template frequency vs historical average.
    For phase 1 with mock data (single day), we compare per-template
    hourly max vs hourly mean to find bursty patterns.
    """
    anomalies = []

    rows = conn.execute("""
        SELECT t.id, t.template_text,
               CAST(strftime('%H', r.timestamp) AS INTEGER) AS hour,
               COUNT(*) AS cnt
        FROM raw_logs r
        JOIN log_template_map m ON r.id = m.log_id
        JOIN templates t ON m.template_id = t.id
        WHERE r.timestamp LIKE ?
          AND r.level IN ('ERROR', 'WARN')
        GROUP BY t.id, hour
    """, (f"{today}%",)).fetchall()

    template_hourly: dict[int, dict] = {}
    template_names: dict[int, str] = {}
    for tid, ttext, hour, cnt in rows:
        if tid not in template_hourly:
            template_hourly[tid] = {}
            template_names[tid] = ttext
        template_hourly[tid][hour] = cnt

    for tid, hourly in template_hourly.items():
        counts = [hourly.get(h, 0) for h in range(24)]
        non_zero = [c for c in counts if c > 0]
        if len(non_zero) < 2:
            continue
        avg = np.mean(non_zero)
        peak = max(counts)
        peak_hour = counts.index(peak)

        if avg > 0 and peak / avg >= ANOMALY_FREQUENCY_SHIFT_RATIO:
            anomalies.append({
                "type": "frequency",
                "severity": "medium",
                "template_id": tid,
                "details": json.dumps({
                    "template": template_names[tid],
                    "peak_hour": peak_hour,
                    "peak_count": int(peak),
                    "avg_count": round(float(avg), 2),
                    "ratio": round(float(peak / avg), 2),
                }),
            })

    return anomalies


def run(conn: sqlite3.Connection) -> dict:
    today = datetime.now().strftime("%Y-%m-%d")
    now = datetime.now().isoformat()

    all_anomalies = []
    all_anomalies.extend(detect_volume_spikes(conn, today))
    all_anomalies.extend(detect_frequency_shifts(conn, today))

    # For new_template detection, skip on first run since everything is "new".
    # Check if we have data from previous days.
    prev_days = conn.execute(
        "SELECT COUNT(DISTINCT date(timestamp)) FROM raw_logs WHERE date(timestamp) < ?", (today,)
    ).fetchone()[0]

    if prev_days > 0:
        all_anomalies.extend(detect_new_templates(conn, today))
    else:
        # First run — flag only novel/unusual templates (high count outliers excluded)
        new_t = detect_new_templates(conn, today)
        # Only keep low-count ones (truly unusual patterns)
        all_anomalies.extend([a for a in new_t if json.loads(a["details"])["count"] < 30])

    # Store in DB
    cursor = conn.cursor()
    for anomaly in all_anomalies:
        cursor.execute(
            "INSERT INTO anomalies (detected_at, type, severity, template_id, details) VALUES (?, ?, ?, ?, ?)",
            (now, anomaly["type"], anomaly["severity"], anomaly.get("template_id"), anomaly["details"])
        )
    conn.commit()

    stats = {
        "total_anomalies": len(all_anomalies),
        "volume_spikes": sum(1 for a in all_anomalies if a["type"] == "volume"),
        "new_templates": sum(1 for a in all_anomalies if a["type"] == "new_template"),
        "frequency_shifts": sum(1 for a in all_anomalies if a["type"] == "frequency"),
    }
    return stats
