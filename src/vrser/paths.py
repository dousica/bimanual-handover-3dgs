"""Centralized filesystem paths for the VRSER project."""
from pathlib import Path

# src/vrser/paths.py -> parents[2] is the repository root (VRSER/)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"
MODELS_DIR = PROJECT_ROOT / "models"
RECORDS_DIR = PROJECT_ROOT / "records"


def config_file(root: Path, name: str) -> Path:
    """Resolve a static config file under `<root>/config/<name>`, falling back to `<root>/<name>`."""
    root = Path(root)
    candidate = root / "config" / name
    if candidate.is_file():
        return candidate
    return root / name
