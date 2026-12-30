import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from database.db_manager import DatabaseManager


@pytest.fixture
def db(tmp_path):
    manager = DatabaseManager(tmp_path / "test.db")
    yield manager
    manager.close()


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    """Undo settings changed by a test and keep its files out of the project."""
    for key in config.SETTING_TYPES:
        monkeypatch.setattr(config, key, getattr(config, key))
    monkeypatch.setattr("analysis.context_model._MODELS_DIR", tmp_path)
