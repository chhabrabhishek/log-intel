#!/usr/bin/env python3
"""Streamlit Dashboard for Log Intelligence."""

import json
import sqlite3

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import DB_PATH, OLLAMA_BASE_URL, OLLAMA_MODEL
from chat import SYSTEM_PROMPT, extract_sql, execute_sql
from pipeline.openai_utils import get_client, chat_completion

st.set_page_config(page_title="Log Intelligence", layout="wide")

# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------

@st.cache_resource
def get_db_connection():
    return sqlite3.connect(str(DB_PATH), check_same_thread=False)


@st.cache_resource
def get_llm_client():
    return get_client()


# ---------------------------------------------------------------------------
# Cached queries
# ---------------------------------------------------------------------------

@st.cache_data(ttl=300)
def query_df(sql: str) -> pd.DataFrame:
    conn = get_db_connection()
    return pd.read_sql_query(sql, conn)


@st.cache_data(ttl=300)
def query_scalar(sql: str):
    conn = get_db_connection()
    row = conn.execute(sql).fetchone()
    return row[0] if row else 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SEVERITY_COLOR = {"high": "#e74c3c", "medium": "#e67e22", "low": "#f1c40f"}


def _empty_guard(df: pd.DataFrame, msg: str = "No data found. Run the pipeline first.") -> bool:
    """Return True (and show warning) when df is empty."""
    if df.empty:
        st.warning(msg)
        return True
    return False


# ===================================================================
# TAB 1 — Overview
# ===================================================================

def tab_overview():
    total_logs = query_scalar("SELECT COUNT(*) FROM raw_logs")
    if total_logs == 0:
        st.warning("No data found. Run the pipeline first.")
        return

    total_errors = query_scalar("SELECT COUNT(*) FROM raw_logs WHERE level='ERROR'")
    error_rate = round(total_errors * 100.0 / total_logs, 2) if total_logs else 0
    total_anomalies = query_scalar("SELECT COUNT(*) FROM anomalies")
    total_clusters = query_scalar("SELECT COUNT(*) FROM clusters")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Logs", f"{total_logs:,}")
    c2.metric("Total Errors", f"{total_errors:,}")
    c3.metric("Error Rate", f"{error_rate}%")
    c4.metric("Anomalies", f"{total_anomalies:,}")
    c5.metric("Clusters", f"{total_clusters:,}")

    st.markdown("---")

    # Hourly log volume heatmap
    st.subheader("Hourly Log Volume by Level")
    heatmap_df = query_df(
        "SELECT CAST(strftime('%H', timestamp) AS INTEGER) AS hour, level, COUNT(*) AS cnt "
        "FROM raw_logs GROUP BY hour, level"
    )
    if not _empty_guard(heatmap_df, "No log data for heatmap."):
        pivot = heatmap_df.pivot_table(index="level", columns="hour", values="cnt", fill_value=0)
        pivot = pivot.reindex(columns=range(24), fill_value=0)
        fig = px.imshow(
            pivot,
            labels=dict(x="Hour of Day", y="Log Level", color="Count"),
            aspect="auto",
            color_continuous_scale="YlOrRd",
        )
        fig.update_layout(margin=dict(l=0, r=0, t=30, b=0))
        st.plotly_chart(fig, use_container_width=True)

    # Top 10 error templates
    st.subheader("Top 10 Error Templates")
    top_errors_df = query_df(
        "SELECT t.template_text, COUNT(*) AS cnt "
        "FROM raw_logs r "
        "JOIN log_template_map m ON r.id = m.log_id "
        "JOIN templates t ON m.template_id = t.id "
        "WHERE r.level = 'ERROR' "
        "GROUP BY t.id ORDER BY cnt DESC LIMIT 10"
    )
    if not _empty_guard(top_errors_df, "No error templates found."):
        fig = px.bar(top_errors_df, x="cnt", y="template_text", orientation="h",
                     labels={"cnt": "Count", "template_text": "Template"})
        fig.update_layout(yaxis=dict(autorange="reversed"), margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, use_container_width=True)

    # Daily summary
    st.subheader("Latest Daily Summary")
    summary = query_scalar("SELECT summary_text FROM daily_summaries ORDER BY id DESC LIMIT 1")
    if summary:
        with st.expander("View Summary", expanded=True):
            st.markdown(summary)
    else:
        st.info("No daily summary available yet.")


# ===================================================================
# TAB 2 — Clusters
# ===================================================================

def tab_clusters():
    templates_df = query_df("SELECT id, template_text, count, embedding FROM templates")
    clusters_df = query_df("SELECT id, name, description, template_ids FROM clusters")

    if _empty_guard(templates_df):
        return

    # Build cluster assignment map: template_id -> cluster_id/name
    tmpl_to_cluster: dict[int, str] = {}
    cluster_member_count: dict[int, int] = {}
    for _, crow in clusters_df.iterrows():
        tids = json.loads(crow["template_ids"]) if crow["template_ids"] else []
        cluster_member_count[crow["id"]] = len(tids)
        for tid in tids:
            tmpl_to_cluster[tid] = crow["name"]

    # UMAP projection
    st.subheader("2D Cluster Visualization (UMAP)")
    embeddings = []
    valid_ids = []
    for _, row in templates_df.iterrows():
        blob = row["embedding"]
        if blob is not None and len(blob) > 0:
            embeddings.append(np.frombuffer(blob, dtype=np.float32))
            valid_ids.append(row["id"])

    if len(embeddings) < 2:
        st.warning("Not enough template embeddings for UMAP projection (need ≥ 2).")
    else:
        import umap

        mat = np.vstack(embeddings)
        n_neighbors = min(15, len(mat) - 1)
        reducer = umap.UMAP(n_components=2, n_neighbors=n_neighbors, random_state=42)
        coords = reducer.fit_transform(mat)

        plot_df = pd.DataFrame({"x": coords[:, 0], "y": coords[:, 1], "template_id": valid_ids})
        text_map = templates_df.set_index("id")["template_text"].to_dict()
        count_map = templates_df.set_index("id")["count"].to_dict()
        plot_df["template_text"] = plot_df["template_id"].map(text_map)
        plot_df["count"] = plot_df["template_id"].map(count_map)
        plot_df["cluster"] = plot_df["template_id"].map(tmpl_to_cluster).fillna("Unclustered")

        fig = px.scatter(
            plot_df, x="x", y="y", color="cluster",
            hover_data=["template_text", "count"],
            labels={"x": "UMAP-1", "y": "UMAP-2"},
        )
        fig.update_layout(margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, use_container_width=True)

    # Cluster table
    st.subheader("All Clusters")
    if _empty_guard(clusters_df, "No clusters found."):
        return

    table_rows = []
    for _, crow in clusters_df.iterrows():
        tids = json.loads(crow["template_ids"]) if crow["template_ids"] else []
        table_rows.append({
            "Name": crow["name"],
            "Description": crow["description"],
            "Member Count": len(tids),
        })
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True)

    # Expanders per cluster
    for _, crow in clusters_df.iterrows():
        tids = json.loads(crow["template_ids"]) if crow["template_ids"] else []
        with st.expander(f"{crow['name']} — {len(tids)} templates"):
            member_df = templates_df[templates_df["id"].isin(tids)][["id", "template_text", "count"]]
            st.dataframe(member_df, use_container_width=True)


# ===================================================================
# TAB 3 — Anomalies
# ===================================================================

def tab_anomalies():
    anomalies_df = query_df("SELECT * FROM anomalies")
    if _empty_guard(anomalies_df):
        return

    # Parse details JSON
    anomalies_df["details_parsed"] = anomalies_df["details"].apply(
        lambda d: json.loads(d) if d else {}
    )
    anomalies_df["hour"] = anomalies_df["details_parsed"].apply(
        lambda d: d.get("hour", d.get("peak_hour", None))
    )

    col1, col2 = st.columns(2)

    # Anomaly timeline
    with col1:
        st.subheader("Anomaly Timeline")
        timeline_df = anomalies_df.dropna(subset=["hour"]).copy()
        if timeline_df.empty:
            st.info("No hour information in anomaly details.")
        else:
            timeline_df["hour"] = timeline_df["hour"].astype(int)
            sev_order = {"high": 3, "medium": 2, "low": 1}
            timeline_df["sev_size"] = timeline_df["severity"].map(sev_order).fillna(1)
            fig = px.scatter(
                timeline_df, x="hour", y="type", color="severity", size="sev_size",
                color_discrete_map=SEVERITY_COLOR,
                labels={"hour": "Hour of Day", "type": "Anomaly Type"},
            )
            fig.update_layout(margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig, use_container_width=True)

    # Severity breakdown
    with col2:
        st.subheader("Severity Breakdown")
        sev_counts = anomalies_df["severity"].value_counts().reset_index()
        sev_counts.columns = ["severity", "count"]
        fig = px.bar(
            sev_counts, x="severity", y="count", color="severity",
            color_discrete_map=SEVERITY_COLOR,
        )
        fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    # Correlated groups
    st.subheader("Correlated Anomaly Groups")
    corr_df = query_df("SELECT * FROM anomaly_correlations")
    if corr_df.empty:
        st.info("No anomaly correlations found.")
    else:
        for _, crow in corr_df.iterrows():
            details = json.loads(crow["details"]) if crow["details"] else {}
            anomaly_ids = json.loads(crow["anomaly_ids"]) if crow["anomaly_ids"] else []
            note = details.get("note", json.dumps(details))
            with st.expander(f"🔗 {crow['link_type']} — {len(anomaly_ids)} anomalies"):
                st.markdown(f"**Link type:** {crow['link_type']}")
                st.markdown(f"**Note:** {note}")
                st.markdown(f"**Anomaly IDs:** {', '.join(str(a) for a in anomaly_ids)}")

    # Full anomaly table
    st.subheader("All Anomalies")
    display_df = anomalies_df.drop(columns=["details_parsed"]).copy()
    st.dataframe(display_df, use_container_width=True)


# ===================================================================
# TAB 4 — Chat
# ===================================================================

def tab_chat():
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
        ]

    # Display conversation (skip system message)
    for msg in st.session_state.chat_messages[1:]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("_sql"):
                with st.expander("Executed SQL"):
                    st.code(msg["_sql"], language="sql")

    user_input = st.chat_input("Ask about your logs…")
    if not user_input:
        return

    # Append and display user message
    st.session_state.chat_messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    client = get_llm_client()
    conn = get_db_connection()

    # First LLM call
    with st.spinner("Thinking…"):
        api_messages = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.chat_messages
        ]
        assistant_msg = chat_completion(client, api_messages)

    sql = extract_sql(assistant_msg)
    if sql:
        result = execute_sql(conn, sql)

        # Build follow-up for summarization
        followup = (
            f"Query results:\n```\n{result}\n```\n"
            "Summarize these results concisely. Lead with the key finding. "
            "State exact counts and percentages. Flag any anomalies by severity. "
            "End with 1-2 specific actionable steps. Do NOT explain how the schema works. Max 8-10 lines."
        )
        api_messages.append({"role": "assistant", "content": assistant_msg})
        api_messages.append({"role": "user", "content": followup})

        with st.spinner("Analyzing results…"):
            final_answer = chat_completion(client, api_messages)

        with st.chat_message("assistant"):
            st.markdown(final_answer)
            with st.expander("Executed SQL"):
                st.code(sql, language="sql")

        # Store the intermediate exchange for context continuity
        st.session_state.chat_messages.append(
            {"role": "assistant", "content": final_answer, "_sql": sql}
        )
    else:
        st.session_state.chat_messages.append(
            {"role": "assistant", "content": assistant_msg}
        )
        with st.chat_message("assistant"):
            st.markdown(assistant_msg)

    # Keep conversation manageable
    if len(st.session_state.chat_messages) > 21:
        st.session_state.chat_messages = (
            [st.session_state.chat_messages[0]]
            + st.session_state.chat_messages[-20:]
        )


# ===================================================================
# Main
# ===================================================================

def main():
    st.title("📊 Log Intelligence Dashboard")

    tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Clusters", "Anomalies", "Chat"])

    with tab1:
        tab_overview()
    with tab2:
        tab_clusters()
    with tab3:
        tab_anomalies()
    with tab4:
        tab_chat()


if __name__ == "__main__":
    main()
