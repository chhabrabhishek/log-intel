import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = PROJECT_ROOT / "log_intel.db"

# Ollama (local LLM)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

# Anomaly detection thresholds
ANOMALY_ZSCORE_THRESHOLD = 3.0
ANOMALY_FREQUENCY_SHIFT_RATIO = 3.0
TREND_WINDOW_DAYS = 7
TREND_ERROR_RATE_THRESHOLD = 1.5  # today's error rate must be ≥1.5× the moving avg
TREND_WORSENING_MIN_DAYS = 3     # require ≥3 days of history to detect worsening
CORRELATION_TIME_WINDOW_HOURS = 3  # anomalies within this many hours are time-correlated

# Drain3
DRAIN_DEPTH = 4
DRAIN_SIM_TH = 0.4

# Clustering
HDBSCAN_MIN_CLUSTER_SIZE = 2
HDBSCAN_MIN_SAMPLES = 1
