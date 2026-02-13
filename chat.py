#!/usr/bin/env python3
"""
CLI Chat Interface for Log Intelligence.
Ask natural language questions about your logs — powered by Ollama.
"""

import json
import sqlite3
import sys
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.table import Table
from config import DB_PATH
from pipeline.openai_utils import get_client, chat_completion

console = Console()

SYSTEM_PROMPT = """You are a concise log intelligence assistant for operations engineers.

## Database Schema

raw_logs: id, timestamp (ISO), source (e.g. 'app-server','kernel','sshd'), level ('DEBUG','INFO','WARN','ERROR'), message
templates: id, template_text (pattern with <*> placeholders), drain_cluster_id, first_seen, last_seen, count
log_template_map: log_id FK->raw_logs, template_id FK->templates
clusters: id, name, description, template_ids (JSON array)
anomalies: id, detected_at, type ('volume'|'new_template'|'frequency'), severity ('low'|'medium'|'high'), template_id FK, details (JSON with hour, count, zscore, ratio etc.)
daily_summaries: id, date, summary_text, top_errors (JSON), anomaly_count

## Query Strategy
Write ONE SQL query in a ```sql``` block. Make it rich — use JOINs and aggregations to get everything in one shot. Always include:
- COUNT(*) and percentages where relevant
- GROUP BY for breakdowns (by template, by hour, by severity)
- JOIN with anomalies table to flag if a pattern has known anomalies
- ORDER BY count DESC, LIMIT to top results

Example good query for "tell me about db errors":
```sql
SELECT t.template_text, COUNT(*) as cnt,
       ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM raw_logs WHERE level='ERROR'), 1) as pct_of_errors,
       MIN(r.timestamp) as first_occurrence, MAX(r.timestamp) as last_occurrence,
       COUNT(DISTINCT strftime('%H', r.timestamp)) as hours_affected,
       a.type as anomaly_type, a.severity as anomaly_severity, a.details as anomaly_details
FROM raw_logs r
JOIN log_template_map m ON r.id = m.log_id
JOIN templates t ON m.template_id = t.id
LEFT JOIN anomalies a ON a.template_id = t.id
WHERE r.level = 'ERROR' AND t.template_text LIKE '%database%'
GROUP BY t.id ORDER BY cnt DESC
```

## Response Rules
1. Be concise — max 8-10 lines for the answer
2. Lead with the key finding: what, how many, how bad
3. Always state counts and percentages, not vague descriptions
4. If anomalies exist for a pattern, mention severity and type
5. Give 1-2 specific actionable next steps, not generic advice
6. NEVER explain how the database schema or templates work — the user already knows
7. NEVER use filler phrases like "it appears that" or "it seems like"
8. Use bullet points for multiple findings
9. Only use SELECT queries"""

HELP_TEXT = """
**Commands:**
- `/help` — Show this help message
- `/summary` — Show the latest daily summary
- `/clusters` — List all log clusters
- `/anomalies` — List all detected anomalies
- `/schema` — Show database schema
- `/quit` — Exit the chat
"""


def execute_sql(conn: sqlite3.Connection, sql: str) -> str:
    """Execute a SELECT query and return formatted results."""
    sql = sql.strip().rstrip(";")
    if not sql.upper().startswith("SELECT"):
        return "Error: Only SELECT queries are allowed."
    try:
        cursor = conn.execute(sql)
        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        rows = cursor.fetchall()
        if not rows:
            return "No results found."
        # Format as a readable table string
        result_lines = [" | ".join(columns)]
        result_lines.append("-" * len(result_lines[0]))
        for row in rows[:50]:  # Cap at 50 rows
            result_lines.append(" | ".join(str(v) for v in row))
        if len(rows) > 50:
            result_lines.append(f"... and {len(rows) - 50} more rows")
        return "\n".join(result_lines)
    except Exception as e:
        return f"SQL Error: {e}"


def extract_sql(text: str) -> str | None:
    """Extract SQL query from markdown code block."""
    if "```sql" in text:
        start = text.index("```sql") + 6
        end = text.index("```", start)
        return text[start:end].strip()
    if "```" in text:
        start = text.index("```") + 3
        end = text.index("```", start)
        candidate = text[start:end].strip()
        if candidate.upper().startswith("SELECT"):
            return candidate
    return None


def handle_command(conn: sqlite3.Connection, command: str) -> str | None:
    """Handle slash commands. Returns response text or None if not a command."""
    cmd = command.strip().lower()

    if cmd == "/help":
        return HELP_TEXT

    if cmd == "/quit":
        console.print("[dim]Goodbye![/dim]")
        sys.exit(0)

    if cmd == "/summary":
        row = conn.execute("SELECT summary_text FROM daily_summaries ORDER BY id DESC LIMIT 1").fetchone()
        return row[0] if row else "No daily summary found. Run the pipeline first."

    if cmd == "/clusters":
        rows = conn.execute("SELECT name, description, template_ids FROM clusters ORDER BY name").fetchall()
        if not rows:
            return "No clusters found."
        lines = []
        for name, desc, tids in rows:
            count = len(json.loads(tids))
            lines.append(f"**{name}** ({count} templates)\n  {desc}")
        return "\n\n".join(lines)

    if cmd == "/anomalies":
        rows = conn.execute(
            "SELECT type, severity, details FROM anomalies ORDER BY severity DESC, type"
        ).fetchall()
        if not rows:
            return "No anomalies detected."
        lines = []
        for atype, severity, details_json in rows:
            details = json.loads(details_json)
            template = details.get("template", "N/A")[:80]
            lines.append(f"[{severity.upper()}] {atype}: {template}")
        return f"**{len(rows)} anomalies detected:**\n\n" + "\n".join(lines)

    if cmd == "/schema":
        return ("**Tables:** raw_logs, templates, log_template_map, clusters, anomalies, daily_summaries\n\n"
                "Use natural language to query any of these. Example: *'What were the top 5 error types today?'*")

    return None


def chat_loop(conn: sqlite3.Connection, client):
    """Main chat REPL."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    console.print(Panel(
        "[bold]Log Intelligence Chat[/bold]\n"
        "Ask questions about your logs in natural language.\n"
        "Type [cyan]/help[/cyan] for commands, [cyan]/quit[/cyan] to exit.",
        style="blue"
    ))

    while True:
        try:
            user_input = console.input("\n[bold cyan]You>[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye![/dim]")
            break

        if not user_input:
            continue

        # Check for slash commands
        cmd_result = handle_command(conn, user_input)
        if cmd_result is not None:
            console.print(Panel(Markdown(cmd_result), style="green"))
            continue

        # Send to LLM
        messages.append({"role": "user", "content": user_input})

        with console.status("[bold cyan]Thinking..."):
            assistant_msg = chat_completion(client, messages)

        messages.append({"role": "assistant", "content": assistant_msg})

        # Check if the response contains a SQL query
        sql = extract_sql(assistant_msg)
        if sql:
            console.print(f"[dim]Running: {sql[:100]}...[/dim]" if len(sql) > 100 else f"[dim]Running: {sql}[/dim]")
            result = execute_sql(conn, sql)

            # Send results back to get a natural language answer
            messages.append({"role": "user", "content": (
                f"Query results:\n```\n{result}\n```\n"
                "Summarize these results concisely. Lead with the key finding. "
                "State exact counts and percentages. Flag any anomalies by severity. "
                "End with 1-2 specific actionable steps. Do NOT explain how the schema works. Max 8-10 lines."
            )})

            with console.status("[bold cyan]Analyzing results..."):
                final_answer = chat_completion(client, messages)

            messages.append({"role": "assistant", "content": final_answer})
            console.print(Panel(Markdown(final_answer), title="[bold]Answer[/bold]", style="green"))
        else:
            console.print(Panel(Markdown(assistant_msg), title="[bold]Answer[/bold]", style="green"))

        # Keep conversation manageable (last 20 messages + system)
        if len(messages) > 21:
            messages = [messages[0]] + messages[-20:]


def main():
    conn = sqlite3.connect(str(DB_PATH))

    # Check if data exists
    count = conn.execute("SELECT COUNT(*) FROM raw_logs").fetchone()[0]
    if count == 0:
        console.print("[red]No data found. Run [cyan]python run_pipeline.py[/cyan] first.[/red]")
        sys.exit(1)

    console.print(f"[dim]Connected to database with {count} log entries.[/dim]")

    client = get_client()
    chat_loop(conn, client)
    conn.close()


if __name__ == "__main__":
    main()
