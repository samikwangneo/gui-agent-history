"""Project paths. Everything lives inside the project folder so disk use is visible
with `du -sh` (important on Nexus, where the home quota is 30 GB)."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("GAH_ROOT", Path(__file__).resolve().parent.parent))
DATA_DIR = Path(os.environ.get("GAH_DATA", ROOT / "data"))
M2W_DIR = DATA_DIR / "mind2web"          # processed steps + frames
RAW_DIR = DATA_DIR / "raw"               # temporary parquet downloads (deleted after prep)
MODEL_DIR = Path(os.environ.get("GAH_MODEL", ROOT / "models" / "Qwen2.5-VL-3B-Instruct"))
RESULTS_DIR = Path(os.environ.get("GAH_RESULTS", ROOT / "results"))

SPLITS = ("test_task", "test_website", "test_domain")
SPLIT_NAMES = {"test_task": "Cross-Task", "test_website": "Cross-Website", "test_domain": "Cross-Domain"}
