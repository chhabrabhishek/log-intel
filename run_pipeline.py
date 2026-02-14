#!/usr/bin/env python3
"""
Log Intelligence Pipeline — Main Orchestrator
Runs: mock data → parse → cluster → anomaly detection → daily summary
"""

import argparse
import sqlite3
import sys
import time
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.markdown import Markdown

from config import DB_PATH
from setup_db import init_db
from mock_generator import generate_logs
from pipeline import parser, template_merger, clusterer, anomaly, summarizer

console = Console()


def run_step(name: str, active_text: str, func, *args):
    """Run a pipeline step with rich status spinner."""
    with console.status(f"[bold cyan]{active_text}..."):
        start = time.time()
        result = func(*args)
        elapsed = time.time() - start
    console.print(f"  [green]✓[/green] {name} ({elapsed:.1f}s)")
    return result


def print_stats(parse_stats, merge_stats, cluster_stats, anomaly_stats, summary_stats):
    """Print a summary table of pipeline results."""
    table = Table(title="Pipeline Results", show_header=True, header_style="bold magenta")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")

    table.add_row("Total logs ingested", str(parse_stats["total_logs"]))
    table.add_row("Unique templates (Drain3)", str(parse_stats["unique_templates"]))
    table.add_row("Templates merged by LLM", str(merge_stats.get("templates_merged", 0)))
    table.add_row("Clusters formed", str(cluster_stats["clusters_formed"]))
    table.add_row("Noise templates", str(cluster_stats.get("noise_templates", 0)))
    table.add_row("History days", str(anomaly_stats.get("history_days", 0)))
    table.add_row("Total anomalies", str(anomaly_stats["total_anomalies"]))
    table.add_row("  Volume spikes", str(anomaly_stats["volume_spikes"]))
    table.add_row("  New templates", str(anomaly_stats["new_templates"]))
    table.add_row("  Frequency shifts", str(anomaly_stats["frequency_shifts"]))
    table.add_row("  Error rate trends", str(anomaly_stats.get("error_rate_trends", 0)))
    table.add_row("  Worsening patterns", str(anomaly_stats.get("worsening_patterns", 0)))
    corr_groups = anomaly_stats.get("correlation_groups", 0)
    corr_count = anomaly_stats.get("correlated_anomalies", 0)
    table.add_row("Correlated groups", f"{corr_groups} ({corr_count} anomalies linked)")
    table.add_row("Summary generated", "Yes" if summary_stats["summary_length"] > 0 else "No")

    console.print()
    console.print(table)


def main():
    arg_parser = argparse.ArgumentParser(description="Log Intelligence Pipeline")
    arg_parser.add_argument(
        "--fresh", action="store_true",
        help="Wipe the database and reprocess all logs from scratch",
    )
    args = arg_parser.parse_args()

    mode_label = "Fresh run" if args.fresh else "Incremental"
    console.print(Panel(f"[bold]Log Intelligence Pipeline[/bold]\n{mode_label} — Parse, Cluster, Detect, Summarize", style="blue"))

    # Step 0: Initialize DB
    console.print("\n[bold]Step 0:[/bold] Database setup")
    init_db()
    console.print("  [green]✓[/green] Database ready")

    conn = sqlite3.connect(str(DB_PATH))

    if args.fresh:
        existing = conn.execute("SELECT COUNT(*) FROM raw_logs").fetchone()[0]
        if existing > 0:
            console.print(f"\n[yellow]Clearing {existing} existing logs for fresh run...[/yellow]")
            conn.executescript(
                "DELETE FROM raw_logs; DELETE FROM templates; DELETE FROM log_template_map; "
                "DELETE FROM clusters; DELETE FROM anomalies; DELETE FROM anomaly_correlations; "
                "DELETE FROM daily_summaries; DELETE FROM daily_stats; DELETE FROM pipeline_watermark;"
            )
            conn.commit()

    # Step 1: Generate mock data
    # In incremental mode, check the watermark first — if it already covers
    # existing data, skip the (deterministic) mock generator entirely.
    watermark = parser.get_watermark(conn)
    if not args.fresh and watermark is not None:
        console.print("\n[bold]Step 1:[/bold] Mock data generation")
        console.print("  [dim]Skipped — watermark set, using existing data. Pass --fresh to regenerate.[/dim]")
    else:
        console.print("\n[bold]Step 1:[/bold] Mock data generation")
        run_step("Mock data generated", "Generating logs", generate_logs)

    # Step 2: Parse logs with Drain3
    console.print("\n[bold]Step 2:[/bold] Template mining (Drain3)")
    parse_stats = run_step("Templates extracted", "Mining log templates", parser.run, conn, args.fresh)
    if parse_stats["total_logs"] == 0 and parse_stats.get("incremental"):
        console.print("    [yellow]No new logs to ingest. Run with --fresh to reprocess, or add new log files to data/raw/.[/yellow]")
        conn.close()
        return
    console.print(f"    Logs: {parse_stats['total_logs']}, Templates: {parse_stats['unique_templates']}")

    # Step 2.5: LLM template merge
    console.print("\n[bold]Step 2.5:[/bold] LLM template merge")
    merge_stats = run_step("Templates merged", "Merging duplicate templates via LLM", template_merger.run, conn)
    if merge_stats["templates_merged"] > 0:
        console.print(f"    Merged {merge_stats['templates_merged']} duplicates into {merge_stats['merge_groups']} groups")
    else:
        console.print("    No duplicates found")

    # Step 3: Cluster templates
    console.print("\n[bold]Step 3:[/bold] Semantic clustering (Ollama embeddings + HDBSCAN)")
    cluster_stats = run_step("Clusters formed", "Embedding and clustering templates", clusterer.run, conn)
    embedded = cluster_stats.get("templates_embedded", 0)
    cached = cluster_stats.get("templates_cached", 0)
    console.print(f"    Clusters: {cluster_stats['clusters_formed']}, Noise: {cluster_stats.get('noise_templates', 0)}")
    console.print(f"    Embeddings: {cached} cached, {embedded} newly computed")

    # Step 4: Anomaly detection
    console.print("\n[bold]Step 4:[/bold] Anomaly detection")
    anomaly_stats = run_step("Anomalies detected", "Scanning for anomalies", anomaly.run, conn)
    console.print(f"    Found: {anomaly_stats['total_anomalies']} anomalies, {anomaly_stats.get('correlation_groups', 0)} correlated groups")

    # Step 5: Daily summary
    console.print("\n[bold]Step 5:[/bold] Daily summary generation (Ollama)")
    summary_stats = run_step("Summary generated", "Generating daily summary", summarizer.run, conn)

    # Print results
    print_stats(parse_stats, merge_stats, cluster_stats, anomaly_stats, summary_stats)

    # Show the daily summary
    summary_row = conn.execute("SELECT summary_text FROM daily_summaries ORDER BY id DESC LIMIT 1").fetchone()
    if summary_row:
        console.print()
        console.print(Panel(Markdown(summary_row[0]), title="[bold]Daily Summary[/bold]", style="green"))

    conn.close()
    console.print("\n[bold green]Pipeline complete![/bold green] Run [cyan]python chat.py[/cyan] to query your data.\n")


if __name__ == "__main__":
    main()
