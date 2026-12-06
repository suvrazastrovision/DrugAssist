"""The full-corpus production overlay keeps defaults and resolves paths outside the repository."""

import pytest

from src.utils import config as config_module
from src.utils.config import (
    CODE_ROOT, bulk_paths, bulk_workspace, load_config, load_production_config, merge_config,
)


def test_merge_is_recursive_and_does_not_mutate():
    base = {"a": {"x": 1, "y": 2}, "b": 1}
    merged = merge_config(base, {"a": {"y": 3}, "c": 4})
    assert merged == {"a": {"x": 1, "y": 3}, "b": 1, "c": 4}
    assert base == {"a": {"x": 1, "y": 2}, "b": 1}


def test_production_keeps_default_embedding_and_chunking():
    default, production = load_config(), load_production_config()
    assert production["embedding"] == default["embedding"]
    assert production["embedding"]["dimensions"] == 1536
    assert production["chunking"] == default["chunking"]
    assert production["bulk"]["max_embedding_tokens"] > 0
    assert "bulk" not in default


def test_workspace_from_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("DRUGASSIST_BULK_WORKSPACE", str(tmp_path / "bulk"))
    paths = bulk_paths(load_production_config())
    assert paths["workspace"] == (tmp_path / "bulk").resolve()
    assert paths["chroma_dir"] == paths["workspace"] / "index/chroma"
    assert paths["keyword_db"].parent == paths["workspace"] / "index"


def test_platform_default_used_when_unset(tmp_path, monkeypatch):
    monkeypatch.delenv("DRUGASSIST_BULK_WORKSPACE", raising=False)
    monkeypatch.setattr(config_module, "default_bulk_workspace", lambda: tmp_path / "default")
    assert bulk_workspace({"bulk": {"workspace": None}}) == (tmp_path / "default").resolve()


@pytest.mark.parametrize("inside", ["repo", "onedrive"])
def test_rejects_repository_and_onedrive(tmp_path, monkeypatch, inside):
    target = CODE_ROOT / "data/bulk" if inside == "repo" else tmp_path / "OneDrive/bulk"
    monkeypatch.setenv("DRUGASSIST_BULK_WORKSPACE", str(target))
    with pytest.raises(ValueError, match="outside the repository"):
        bulk_workspace(load_production_config())
