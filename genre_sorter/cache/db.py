"""SQLite feature cache — keyed by filepath + mtime + feature version + mode."""

import os
import sqlite3
from pathlib import Path
from typing import Union

import numpy as np

from genre_sorter.audio.feature_config import FEATURE_VERSION

DEFAULT_CACHE_PATH = Path.home() / ".cache" / "genre_sorter" / "features.db"

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS features (
    filepath TEXT NOT NULL,
    mtime REAL NOT NULL,
    feature_version INTEGER NOT NULL,
    mode TEXT NOT NULL DEFAULT 'librosa',
    features BLOB NOT NULL,
    PRIMARY KEY (filepath, mtime, feature_version, mode)
)
"""


class FeatureCache:
    """Thread-safe SQLite feature cache.

    Each instance creates its own connection, so each QThread should
    instantiate its own FeatureCache.
    """

    def __init__(self, db_path: Union[str, Path, None] = None):
        self.db_path = Path(db_path) if db_path else DEFAULT_CACHE_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(_CREATE_TABLE)
        self._conn.commit()

    def get(self, filepath: str, mode: str = "combined") -> Union[np.ndarray, None]:
        """Retrieve cached features for a file, or None if not cached."""
        mtime = os.path.getmtime(filepath)
        row = self._conn.execute(
            "SELECT features FROM features "
            "WHERE filepath=? AND mtime=? AND feature_version=? AND mode=?",
            (filepath, mtime, FEATURE_VERSION, mode),
        ).fetchone()
        if row is None:
            return None
        return np.frombuffer(row[0], dtype=np.float32).copy()

    def put(self, filepath: str, features: np.ndarray, mode: str = "combined") -> None:
        """Store features for a file."""
        mtime = os.path.getmtime(filepath)
        blob = features.astype(np.float32).tobytes()
        self._conn.execute(
            "INSERT OR REPLACE INTO features "
            "(filepath, mtime, feature_version, mode, features) "
            "VALUES (?, ?, ?, ?, ?)",
            (filepath, mtime, FEATURE_VERSION, mode, blob),
        )
        self._conn.commit()

    def clear(self) -> None:
        """Delete all cached features."""
        self._conn.execute("DELETE FROM features")
        self._conn.commit()

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()

    @property
    def size(self) -> int:
        """Number of cached entries."""
        row = self._conn.execute("SELECT COUNT(*) FROM features").fetchone()
        return row[0]
