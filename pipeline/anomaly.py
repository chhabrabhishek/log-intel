"""
Anomaly detection on parsed log data.
Detectors:
  Intra-day  — volume spikes, frequency shifts (existing)
  Multi-day  — error rate vs 7-day moving average, worsening patterns,
               genuinely new templates (first seen today with prior history)
"""

import json
import sqlite3
from collections import defaultdict
from datetime import datetime, timedelta
import numpy as np
from config import (
    ANOMALY_ZSCORE_THRESHOLD,
    ANOMALY_FREQUENCY_SHIFT_RATIO,
    TREND_WINDOW_DAYS,
    TREND_ERROR_RATE_THRESHOLD,
    TREND_WORSENING_MIN_DAYS,
    CORRELATION_TIME_WINDOW_HOURS,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _history_days(conn: sqlite3.Connection, today: str) -> int:
    """Return the number of distinct prior days with ingested data."""
    row = conn.execute(
        "SELECT COUNT(DISTINCT date) FROM daily_stats WHERE date < ?", (today,)
    ).fetchone()
    return row[0] if row else 0


def _refresh_daily_stats(conn: sqlite3.Connection, today: str):
    """Materialise today's per-template counts into daily_stats."""
    conn.execute("DELETE FROM daily_stats WHERE date = ?", (today,))
    conn.execute("""
        INSERT INTO daily_stats (date, template_id, log_count, error_count)
        SELECT date(r.timestamp), m.template_id, COUNT(*),
               SUM(CASE WHEN r.level = 'ERROR' THEN 1 ELSE 0 END)
        FROM raw_logs r
        JOIN log_template_map m ON r.id = m.log_id
        WHERE date(r.timestamp) = ?
        GROUP BY date(r.timestamp), m.template_id
    """, (today,))
    conn.commit()


# ---------------------------------------------------------------------------
# Intra-day detectors (unchanged logic, cleaned up)
# ---------------------------------------------------------------------------

def detect_volume_spikes(conn: sqlite3.Connection, today: str) -> list[dict]:
    """Flag templates where any hourly count is > mean + Z*stddev across all hours."""
    anomalies = []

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
            continue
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


def detect_frequency_shifts(conn: sqlite3.Connection, today: str) -> list[dict]:
    """Intra-day bursty-hour detection for error/warn templates."""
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


# ---------------------------------------------------------------------------
# Multi-day detectors
# ---------------------------------------------------------------------------

def detect_new_templates(conn: sqlite3.Connection, today: str) -> list[dict]:
    """Flag templates whose first_seen is today — only meaningful when prior
    days exist so that 'new' actually means 'not seen before'."""
    anomalies = []
    rows = conn.execute(
        "SELECT id, template_text, count FROM templates WHERE date(first_seen) = ?",
        (today,)
    ).fetchall()

    for tid, ttext, count in rows:
        severity = "medium" if count > 5 else "low"
        anomalies.append({
            "type": "new_template",
            "severity": severity,
            "template_id": tid,
            "details": json.dumps({
                "template": ttext,
                "count": count,
                "note": "Template first seen today — never observed in prior history",
            }),
        })

    return anomalies


def detect_error_rate_trend(conn: sqlite3.Connection, today: str) -> list[dict]:
    """Compare today's overall error rate to the moving average over the
    previous TREND_WINDOW_DAYS.  Fires when today >= threshold × avg."""
    window_start = (
        datetime.strptime(today, "%Y-%m-%d") - timedelta(days=TREND_WINDOW_DAYS)
    ).strftime("%Y-%m-%d")

    # Historical daily error rate
    hist = conn.execute("""
        SELECT date,
               SUM(error_count) AS errors,
               SUM(log_count) AS total
        FROM daily_stats
        WHERE date >= ? AND date < ?
        GROUP BY date
    """, (window_start, today)).fetchall()

    if not hist:
        return []

    hist_rates = [row[1] / row[2] for row in hist if row[2] > 0]
    if not hist_rates:
        return []
    avg_rate = float(np.mean(hist_rates))

    # Today's rate
    today_row = conn.execute("""
        SELECT SUM(error_count), SUM(log_count)
        FROM daily_stats WHERE date = ?
    """, (today,)).fetchone()
    if not today_row or not today_row[1]:
        return []
    today_rate = today_row[0] / today_row[1]

    if avg_rate > 0 and today_rate / avg_rate >= TREND_ERROR_RATE_THRESHOLD:
        severity = "high" if today_rate / avg_rate >= 2.0 else "medium"
        return [{
            "type": "error_rate_trend",
            "severity": severity,
            "template_id": None,
            "details": json.dumps({
                "today_error_rate": round(today_rate, 4),
                "moving_avg_error_rate": round(avg_rate, 4),
                "ratio": round(today_rate / avg_rate, 2),
                "window_days": len(hist_rates),
                "note": (
                    f"Today's error rate ({today_rate:.2%}) is "
                    f"{today_rate / avg_rate:.1f}× the {len(hist_rates)}-day average ({avg_rate:.2%})"
                ),
            }),
        }]

    return []


def detect_worsening_patterns(conn: sqlite3.Connection, today: str) -> list[dict]:
    """Detect templates whose daily error count has been monotonically
    increasing (or near-monotonically) over the last N days.  Catches
    gradual degradation like growing OOM kills."""
    window_start = (
        datetime.strptime(today, "%Y-%m-%d") - timedelta(days=TREND_WINDOW_DAYS)
    ).strftime("%Y-%m-%d")

    # Fetch per-template daily error counts in the window (including today)
    rows = conn.execute("""
        SELECT template_id, date, error_count
        FROM daily_stats
        WHERE date >= ? AND date <= ? AND error_count > 0
        ORDER BY template_id, date
    """, (window_start, today)).fetchall()

    if not rows:
        return []

    # Group by template
    template_series: dict[int, list[tuple[str, int]]] = defaultdict(list)
    for tid, date, ecnt in rows:
        template_series[tid].append((date, ecnt))

    anomalies = []
    for tid, series in template_series.items():
        if len(series) < TREND_WORSENING_MIN_DAYS:
            continue

        counts = [c for _, c in series]
        # Check for upward trend: count of day-over-day increases
        increases = sum(1 for i in range(1, len(counts)) if counts[i] > counts[i - 1])
        trend_ratio = increases / (len(counts) - 1)

        # Require ≥70% of transitions to be increases AND the last day's count
        # to be at least 2× the first day's count.
        if trend_ratio >= 0.7 and counts[-1] >= 2 * counts[0]:
            # Fetch template text
            ttext = conn.execute(
                "SELECT template_text FROM templates WHERE id = ?", (tid,)
            ).fetchone()
            template_text = ttext[0] if ttext else f"template #{tid}"

            severity = "high" if counts[-1] >= 3 * counts[0] else "medium"
            anomalies.append({
                "type": "worsening_pattern",
                "severity": severity,
                "template_id": tid,
                "details": json.dumps({
                    "template": template_text,
                    "daily_error_counts": {d: c for d, c in series},
                    "first_day_count": counts[0],
                    "latest_count": counts[-1],
                    "growth_factor": round(counts[-1] / counts[0], 2),
                    "trend_days": len(series),
                    "note": (
                        f"Error count grew {counts[-1] / counts[0]:.1f}× over "
                        f"{len(series)} days ({counts[0]} → {counts[-1]})"
                    ),
                }),
            })

    return anomalies


# ---------------------------------------------------------------------------
# Correlation
# ---------------------------------------------------------------------------

class _UnionFind:
    """Minimal union-find for grouping anomaly indices."""

    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb

    def groups(self) -> dict[int, list[int]]:
        g: dict[int, list[int]] = defaultdict(list)
        for i in range(len(self.parent)):
            g[self.find(i)].append(i)
        return g


def _extract_hour(anomaly: dict) -> int | None:
    """Best-effort extraction of a representative hour from an anomaly."""
    details = json.loads(anomaly["details"]) if isinstance(anomaly["details"], str) else anomaly["details"]
    for key in ("hour", "peak_hour"):
        if key in details:
            return int(details[key])
    return None


def _build_template_to_cluster(conn: sqlite3.Connection) -> dict[int, int]:
    """Map template_id → cluster_id from the clusters table."""
    mapping: dict[int, int] = {}
    rows = conn.execute("SELECT id, template_ids FROM clusters").fetchall()
    for cluster_id, tids_json in rows:
        for tid in json.loads(tids_json):
            mapping[tid] = cluster_id
    return mapping


def correlate_anomalies(
    anomaly_rows: list[dict],
    anomaly_db_ids: list[int],
    conn: sqlite3.Connection,
    today: str,
) -> list[dict]:
    """Group anomalies that co-occur by time window and/or cluster.

    Two anomalies are linked if:
      - their peak hours are within CORRELATION_TIME_WINDOW_HOURS of each other, OR
      - their templates belong to the same semantic cluster.

    Connected components are merged via union-find so transitive links
    are captured (A↔B by time, B↔C by cluster → A,B,C grouped).

    Returns the list of correlation group dicts that were stored.
    """
    n = len(anomaly_rows)
    if n < 2:
        return []

    # Gather per-anomaly metadata
    hours: list[int | None] = [_extract_hour(a) for a in anomaly_rows]
    template_to_cluster = _build_template_to_cluster(conn)
    clusters_for: list[int | None] = [
        template_to_cluster.get(a.get("template_id")) if a.get("template_id") else None
        for a in anomaly_rows
    ]

    # Also back-fill anomalies.cluster_id in the DB while we have the mapping
    cursor = conn.cursor()
    for idx, a in enumerate(anomaly_rows):
        cid = clusters_for[idx]
        if cid is not None and a.get("template_id"):
            cursor.execute(
                "UPDATE anomalies SET cluster_id = ? WHERE id = ?",
                (cid, anomaly_db_ids[idx]),
            )

    uf = _UnionFind(n)

    # --- Time-proximity edges ---
    time_edges: set[tuple[int, int]] = set()
    for i in range(n):
        if hours[i] is None:
            continue
        for j in range(i + 1, n):
            if hours[j] is None:
                continue
            if abs(hours[i] - hours[j]) <= CORRELATION_TIME_WINDOW_HOURS:
                uf.union(i, j)
                time_edges.add((i, j))

    # --- Cluster-membership edges ---
    cluster_edges: set[tuple[int, int]] = set()
    cluster_to_indices: dict[int, list[int]] = defaultdict(list)
    for i, cid in enumerate(clusters_for):
        if cid is not None:
            cluster_to_indices[cid].append(i)
    for indices in cluster_to_indices.values():
        for k in range(1, len(indices)):
            uf.union(indices[0], indices[k])
            cluster_edges.add((indices[0], indices[k]))

    # --- Build correlation groups (skip singletons) ---
    groups = {root: members for root, members in uf.groups().items() if len(members) > 1}
    if not groups:
        conn.commit()
        return []

    now = datetime.now().isoformat()
    cursor.execute("DELETE FROM anomaly_correlations WHERE detected_at LIKE ?", (f"{today}%",))

    stored: list[dict] = []
    for members in groups.values():
        member_set = set(members)
        has_time = any(
            (i in member_set and j in member_set) for i, j in time_edges
        )
        has_cluster = any(
            (i in member_set and j in member_set) for i, j in cluster_edges
        )
        if has_time and has_cluster:
            link_type = "time_and_cluster"
        elif has_time:
            link_type = "time_proximity"
        else:
            link_type = "same_cluster"

        member_anomalies = []
        for idx in members:
            details = json.loads(anomaly_rows[idx]["details"]) if isinstance(anomaly_rows[idx]["details"], str) else anomaly_rows[idx]["details"]
            member_anomalies.append({
                "anomaly_id": anomaly_db_ids[idx],
                "type": anomaly_rows[idx]["type"],
                "severity": anomaly_rows[idx]["severity"],
                "template": details.get("template", ""),
                "hour": hours[idx],
                "cluster_id": clusters_for[idx],
            })

        group_detail = {
            "link_type": link_type,
            "anomaly_count": len(members),
            "members": member_anomalies,
            "note": _build_correlation_note(link_type, member_anomalies),
        }

        db_ids = [anomaly_db_ids[idx] for idx in members]
        cursor.execute(
            "INSERT INTO anomaly_correlations (detected_at, anomaly_ids, link_type, details) "
            "VALUES (?, ?, ?, ?)",
            (now, json.dumps(db_ids), link_type, json.dumps(group_detail)),
        )
        stored.append(group_detail)

    conn.commit()
    return stored


def _build_correlation_note(link_type: str, members: list[dict]) -> str:
    types = sorted({m["type"] for m in members})
    hours_seen = sorted({m["hour"] for m in members if m["hour"] is not None})
    cluster_ids = sorted({m["cluster_id"] for m in members if m["cluster_id"] is not None})

    parts = [f"{len(members)} anomalies correlated"]
    if hours_seen:
        if len(hours_seen) == 1:
            parts.append(f"at hour {hours_seen[0]}")
        else:
            parts.append(f"across hours {hours_seen[0]}–{hours_seen[-1]}")
    if cluster_ids:
        parts.append(f"in {'cluster' if len(cluster_ids) == 1 else 'clusters'} {', '.join(map(str, cluster_ids))}")
    parts.append(f"(types: {', '.join(types)})")
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run(conn: sqlite3.Connection) -> dict:
    today = datetime.now().strftime("%Y-%m-%d")
    now = datetime.now().isoformat()

    # Materialise today's stats for trend queries
    _refresh_daily_stats(conn, today)

    prior_days = _history_days(conn, today)

    all_anomalies = []

    # --- Intra-day detectors (always run) ---
    all_anomalies.extend(detect_volume_spikes(conn, today))
    all_anomalies.extend(detect_frequency_shifts(conn, today))

    # --- Multi-day detectors (require prior history) ---
    if prior_days > 0:
        all_anomalies.extend(detect_new_templates(conn, today))
        all_anomalies.extend(detect_error_rate_trend(conn, today))

    if prior_days >= TREND_WORSENING_MIN_DAYS:
        all_anomalies.extend(detect_worsening_patterns(conn, today))

    # Clear today's anomalies before re-inserting (safe for incremental re-runs)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM anomalies WHERE detected_at LIKE ?", (f"{today}%",))
    anomaly_db_ids: list[int] = []
    for a in all_anomalies:
        cursor.execute(
            "INSERT INTO anomalies (detected_at, type, severity, template_id, details) "
            "VALUES (?, ?, ?, ?, ?)",
            (now, a["type"], a["severity"], a.get("template_id"), a["details"]),
        )
        anomaly_db_ids.append(cursor.lastrowid)
    conn.commit()

    # --- Correlation step ---
    correlation_groups = correlate_anomalies(all_anomalies, anomaly_db_ids, conn, today)

    stats = {
        "total_anomalies": len(all_anomalies),
        "volume_spikes": sum(1 for a in all_anomalies if a["type"] == "volume"),
        "new_templates": sum(1 for a in all_anomalies if a["type"] == "new_template"),
        "frequency_shifts": sum(1 for a in all_anomalies if a["type"] == "frequency"),
        "error_rate_trends": sum(1 for a in all_anomalies if a["type"] == "error_rate_trend"),
        "worsening_patterns": sum(1 for a in all_anomalies if a["type"] == "worsening_pattern"),
        "correlation_groups": len(correlation_groups),
        "correlated_anomalies": sum(g["anomaly_count"] for g in correlation_groups),
        "history_days": prior_days,
    }
    return stats
