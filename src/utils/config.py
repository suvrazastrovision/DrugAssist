"""Configuration, canonical serialization, hashes and credential-safe paths."""

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[2]
# A separate process uses this only while preparing an isolated source installation.
ROOT = Path(os.getenv("DRUGASSIST_WORKSPACE", CODE_ROOT)).resolve()


def canonical(value):
    """Serialize a JSON-compatible value with stable key ordering and spacing."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value):
    """Return the SHA-256 digest of a value's canonical JSON representation."""
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def utcnow():
    """Return the current UTC time as an ISO 8601 string."""
    return datetime.now(UTC).isoformat()


def read_json(path):
    """Read and decode a UTF-8 JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    """Write strict UTF-8 JSON through a temporary file and replace the target."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def load_config(path=None):
    """Load an explicit configuration file or the repository default."""
    return read_json(path or CODE_ROOT / "config/default.json")


def merge_config(base, overlay):
    """Return base with overlay applied recursively; overlay values win."""
    merged = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_config(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_production_config(path=None, base=None):
    """Load the default configuration with the full-corpus production overlay applied."""
    overlay = read_json(path or CODE_ROOT / "config/production.json")
    return merge_config(load_config(base), overlay)


def default_bulk_workspace():
    """Return the platform's default bulk workspace outside the repository."""
    if os.name == "nt" and os.getenv("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "DrugAssist/bulk"
    data_home = os.getenv("XDG_DATA_HOME") or Path.home() / ".local/share"
    return Path(data_home) / "DrugAssist/bulk"


def bulk_workspace(config):
    """Resolve the bulk workspace from the environment, configuration or platform default."""
    value = os.getenv("DRUGASSIST_BULK_WORKSPACE") or config["bulk"].get("workspace")
    workspace = Path(value).expanduser() if value else default_bulk_workspace()
    workspace = workspace.resolve()
    if workspace.is_relative_to(CODE_ROOT) or "onedrive" in str(workspace).lower():
        raise ValueError("Use a bulk workspace outside the repository and OneDrive")
    return workspace


def bulk_paths(config, index_dir=None):
    """Return absolute full-corpus index paths inside the bulk workspace.

    index_dir (e.g. "bench-10k") places every index file under that workspace folder instead
    of the configured locations.
    """
    workspace = bulk_workspace(config)
    if index_dir:
        root = workspace / index_dir
        if not root.resolve().is_relative_to(workspace):
            raise ValueError("Index folder must stay inside the bulk workspace")
        return {"workspace": workspace, "chroma_dir": root / "chroma", "keyword_db": root / "keyword.sqlite3",
                "embedding_cache": root / "embeddings.sqlite3", "build_state": root / "build_state.json"}
    names = ("chroma_dir", "keyword_db", "embedding_cache", "build_state")
    return {"workspace": workspace, **{name: workspace / config["bulk"][name] for name in names}}
