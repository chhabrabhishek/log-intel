"""
Generate ~5000 realistic mixed application + infrastructure log entries
with injected anomaly patterns for testing the pipeline.
"""

import json
import random
import os
from datetime import datetime, timedelta
from pathlib import Path
from config import DATA_DIR

random.seed(42)

# --- Log templates ---

APP_NORMAL = [
    (
        "INFO",
        "app-server",
        "Request completed successfully for endpoint /api/{endpoint} in {ms}ms",
    ),
    ("INFO", "app-server", "User {user_id} logged in from {ip}"),
    ("INFO", "app-server", "Cache hit for key {cache_key}, returning cached response"),
    ("DEBUG", "app-server", "Database query executed in {ms}ms: SELECT * FROM {table}"),
    ("INFO", "app-server", "Session created for user {user_id}"),
    ("WARN", "app-server", "Slow query detected on table {table}: {ms}ms"),
    (
        "INFO",
        "api-gateway",
        "Routing request to upstream {service} for path /api/{endpoint}",
    ),
    ("INFO", "worker", "Background job {job_id} completed in {ms}ms"),
    ("DEBUG", "worker", "Processing message from queue {queue_name}"),
    ("INFO", "auth-service", "Token refreshed for user {user_id}"),
]

APP_ERRORS = [
    (
        "ERROR",
        "app-server",
        "HTTP 500 Internal Server Error on /api/{endpoint}: {exception}",
    ),
    ("ERROR", "app-server", "NullPointerException in {class_name}.{method}: {detail}"),
    ("ERROR", "app-server", "Connection timeout to database {db_host} after {ms}ms"),
    (
        "ERROR",
        "api-gateway",
        "Upstream {service} returned HTTP 503 Service Unavailable",
    ),
    (
        "ERROR",
        "auth-service",
        "Authentication failed for user {user_id}: invalid credentials",
    ),
    ("ERROR", "worker", "Failed to process job {job_id}: {exception}"),
    (
        "WARN",
        "app-server",
        "Circuit breaker OPEN for service {service} after {count} failures",
    ),
    ("ERROR", "app-server", "OutOfMemoryError in {class_name}: Java heap space"),
    ("ERROR", "app-server", "SSL handshake failed with {host}: certificate expired"),
]

INFRA_NORMAL = [
    ("INFO", "sshd", "Accepted publickey for {user} from {ip} port {port}"),
    ("INFO", "systemd", "Started {service_name}.service"),
    ("INFO", "systemd", "Stopped {service_name}.service"),
    ("INFO", "kernel", "CPU{cpu_id} frequency set to {freq}MHz"),
    ("INFO", "cron", "Job {cron_job} completed successfully"),
    ("INFO", "dockerd", "Container {container_id} started with image {image}"),
    ("INFO", "kubelet", "Pod {pod_name} in namespace {namespace} is Running"),
]

INFRA_ERRORS = [
    (
        "WARN",
        "kernel",
        "Disk space low on /dev/{disk}: {percent}% used ({gb}GB remaining)",
    ),
    (
        "ERROR",
        "kernel",
        "Out of memory: Kill process {pid} ({process_name}) score {score}",
    ),
    ("WARN", "kernel", "CPU{cpu_id} temperature above threshold: {temp}C"),
    ("ERROR", "sshd", "Failed password for {user} from {ip} port {port}"),
    (
        "ERROR",
        "systemd",
        "Service {service_name}.service failed with exit code {exit_code}",
    ),
    ("WARN", "dockerd", "Container {container_id} exceeded memory limit ({mb}MB)"),
    ("ERROR", "kubelet", "Pod {pod_name} in namespace {namespace} CrashLoopBackOff"),
]

# --- Value generators ---

ENDPOINTS = [
    "users",
    "orders",
    "products",
    "search",
    "checkout",
    "inventory",
    "payments",
    "health",
]
SERVICES = [
    "user-service",
    "order-service",
    "payment-service",
    "inventory-service",
    "notification-service",
]
TABLES = ["users", "orders", "products", "sessions", "audit_log"]
EXCEPTIONS = [
    "java.lang.NullPointerException",
    "java.sql.SQLException",
    "ConnectionRefusedException",
    "TimeoutException",
    "org.springframework.dao.DataAccessException",
]
CLASSES = [
    "UserController",
    "OrderService",
    "PaymentGateway",
    "SessionManager",
    "CacheProvider",
]
METHODS = [
    "processRequest",
    "handlePayment",
    "validateSession",
    "getById",
    "updateRecord",
]
USERS = [f"user_{i}" for i in range(1, 51)]
IPS = [
    f"10.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(1,254)}"
    for _ in range(20)
]
DB_HOSTS = ["db-primary.internal", "db-replica-1.internal", "db-replica-2.internal"]
HOSTS = ["api.partner.com", "cdn.assets.io", "auth.external.com"]
QUEUES = ["order-queue", "notification-queue", "analytics-queue"]
SERVICE_NAMES = ["nginx", "redis", "postgresql", "elasticsearch", "kafka"]
NAMESPACES = ["production", "staging", "monitoring"]
POD_PREFIXES = ["api-server", "worker", "scheduler", "cache"]
IMAGES = ["app:v2.3.1", "worker:v1.8.0", "nginx:1.25", "redis:7.2"]
DISKS = ["sda1", "sdb1", "nvme0n1p1"]
CRON_JOBS = ["backup-db", "rotate-logs", "sync-config", "cleanup-tmp"]


def fill_template(template: str) -> str:
    replacements = {
        "{endpoint}": random.choice(ENDPOINTS),
        "{ms}": str(random.randint(1, 5000)),
        "{user_id}": random.choice(USERS),
        "{ip}": random.choice(IPS),
        "{cache_key}": f"cache:{random.choice(TABLES)}:{random.randint(1,10000)}",
        "{table}": random.choice(TABLES),
        "{service}": random.choice(SERVICES),
        "{job_id}": f"job-{random.randint(10000,99999)}",
        "{queue_name}": random.choice(QUEUES),
        "{exception}": random.choice(EXCEPTIONS),
        "{class_name}": random.choice(CLASSES),
        "{method}": random.choice(METHODS),
        "{detail}": f"line {random.randint(10,500)}",
        "{db_host}": random.choice(DB_HOSTS),
        "{count}": str(random.randint(3, 20)),
        "{host}": random.choice(HOSTS),
        "{user}": random.choice(["root", "admin", "deploy", "ubuntu"]),
        "{port}": str(random.randint(1024, 65535)),
        "{service_name}": random.choice(SERVICE_NAMES),
        "{cpu_id}": str(random.randint(0, 15)),
        "{freq}": str(random.choice([2400, 2800, 3200, 3600])),
        "{cron_job}": random.choice(CRON_JOBS),
        "{container_id}": f"{random.randint(0, 0xffffffffffff):012x}",
        "{image}": random.choice(IMAGES),
        "{pod_name}": f"{random.choice(POD_PREFIXES)}-{random.randint(0, 0xffff):04x}",
        "{namespace}": random.choice(NAMESPACES),
        "{disk}": random.choice(DISKS),
        "{percent}": str(random.randint(85, 99)),
        "{gb}": f"{random.uniform(0.5, 10.0):.1f}",
        "{pid}": str(random.randint(1000, 65535)),
        "{process_name}": random.choice(["java", "python", "node", "redis-server"]),
        "{score}": str(random.randint(500, 1000)),
        "{temp}": str(random.randint(80, 105)),
        "{exit_code}": str(random.choice([1, 2, 127, 137, 143])),
        "{mb}": str(random.choice([512, 1024, 2048, 4096])),
    }
    result = template
    for k, v in replacements.items():
        result = result.replace(k, v)
    return result


# --- Anomaly injection patterns ---

ANOMALY_SPIKE_TEMPLATE = (
    "ERROR",
    "app-server",
    "Connection timeout to database {db_host} after {ms}ms",
)

ANOMALY_NOVEL_TEMPLATE = (
    "ERROR",
    "app-server",
    "CRITICAL: Data corruption detected in shard {shard} of table {table} — checksum mismatch {checksum}",
)

ANOMALY_OOM_TEMPLATE = (
    "ERROR",
    "kernel",
    "Out of memory: Kill process {pid} ({process_name}) score {score}",
)


def generate_novel_log(ts: datetime) -> dict:
    msg = fill_template(ANOMALY_NOVEL_TEMPLATE[2])
    msg = msg.replace("{shard}", str(random.randint(1, 16)))
    msg = msg.replace("{checksum}", f"0x{random.randint(0, 0xffffffff):08x}")
    return {
        "timestamp": ts.isoformat(),
        "source": ANOMALY_NOVEL_TEMPLATE[1],
        "level": ANOMALY_NOVEL_TEMPLATE[0],
        "message": msg,
    }


def generate_logs():
    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    logs_by_hour: dict[int, list] = {h: [] for h in range(24)}

    normal_templates = APP_NORMAL + INFRA_NORMAL
    error_templates = APP_ERRORS + INFRA_ERRORS

    # --- Generate baseline logs (~5000 total) ---
    for _ in range(50000):
        hour = random.choices(
            range(24),
            weights=[
                1,
                1,
                1,
                1,
                1,
                2,
                3,
                5,
                8,
                10,
                10,
                9,
                8,
                9,
                10,
                10,
                8,
                6,
                4,
                3,
                2,
                2,
                1,
                1,
            ],
        )[0]
        ts = today + timedelta(
            hours=hour, minutes=random.randint(0, 59), seconds=random.randint(0, 59)
        )
        level, source, template = random.choice(normal_templates)
        logs_by_hour[hour].append(
            {
                "timestamp": ts.isoformat(),
                "source": source,
                "level": level,
                "message": fill_template(template),
            }
        )

    # Baseline errors (~500)
    for _ in range(10000):
        hour = random.randint(0, 23)
        ts = today + timedelta(
            hours=hour, minutes=random.randint(0, 59), seconds=random.randint(0, 59)
        )
        level, source, template = random.choice(error_templates)
        logs_by_hour[hour].append(
            {
                "timestamp": ts.isoformat(),
                "source": source,
                "level": level,
                "message": fill_template(template),
            }
        )

    # --- ANOMALY 1: Connection timeout spike at hour 14 (2 PM) ---
    for _ in range(4000):
        ts = today + timedelta(
            hours=14, minutes=random.randint(0, 59), seconds=random.randint(0, 59)
        )
        logs_by_hour[14].append(
            {
                "timestamp": ts.isoformat(),
                "source": ANOMALY_SPIKE_TEMPLATE[1],
                "level": ANOMALY_SPIKE_TEMPLATE[0],
                "message": fill_template(ANOMALY_SPIKE_TEMPLATE[2]),
            }
        )

    # --- ANOMALY 2: Novel error appearing at hour 11 (never seen before) ---
    for _ in range(300):
        ts = today + timedelta(
            hours=11, minutes=random.randint(0, 59), seconds=random.randint(0, 59)
        )
        logs_by_hour[11].append(generate_novel_log(ts))

    # --- ANOMALY 3: Gradual OOM increase (hours 16-22) ---
    for hour in range(16, 23):
        count = (hour - 15) * 8  # 8, 16, 24, 32, 40, 48, 56
        for _ in range(count):
            ts = today + timedelta(
                hours=hour, minutes=random.randint(0, 59), seconds=random.randint(0, 59)
            )
            logs_by_hour[hour].append(
                {
                    "timestamp": ts.isoformat(),
                    "source": "kernel",
                    "level": "ERROR",
                    "message": fill_template(ANOMALY_OOM_TEMPLATE[2]),
                }
            )

    # --- Write to files ---
    date_str = today.strftime("%d_%m_%Y")
    total = 0
    for hour, logs in logs_by_hour.items():
        if not logs:
            continue
        logs.sort(key=lambda x: x["timestamp"])
        out_dir = DATA_DIR / date_str
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"{hour:02d}.json"
        with open(out_file, "w") as f:
            json.dump(logs, f, indent=2)
        total += len(logs)
        print(f"  Hour {hour:02d}: {len(logs)} logs -> {out_file}")

    print(f"\nGenerated {total} total logs in {DATA_DIR / date_str}")
    return total


if __name__ == "__main__":
    generate_logs()
