# cache_manager.py
import hashlib
import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol

import diskcache


@dataclass(frozen=True)
class CacheKeyDimensions:
    """Canonical multi-dimensional cache identity for multi-user SaaS & dependency-aware invalidation."""
    tenant_id: str = "default"
    artifact_type: str = "decomposition"
    content_hash: str = ""
    dependency_hashes: Dict[str, str] = None  # type: ignore[assignment]
    model_id: str = "openai/gpt-oss-120b"
    prompt_version: str = "v1"
    schema_version: str = "v1"

    def to_canonical_key(self) -> str:
        payload = {
            "tenant_id": self.tenant_id,
            "artifact_type": self.artifact_type,
            "content_hash": self.content_hash,
            "dependency_hashes": dict(sorted((self.dependency_hashes or {}).items())),
            "model_id": self.model_id,
            "prompt_version": self.prompt_version,
            "schema_version": self.schema_version,
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return f"{self.tenant_id}:{self.artifact_type}:{digest}"


class CacheBackend(Protocol):
    """Pluggable key-value artifact store (DiskCache locally, Redis-ready for SaaS)."""
    def get(self, key: str) -> Optional[str]: ...
    def set(self, key: str, value: str, expire: Optional[int] = None) -> None: ...
    def delete(self, key: str) -> None: ...


class DiskCacheBackend:
    def __init__(self, cache_dir: str):
        try:
            self._cache = diskcache.Cache(cache_dir)
        except Exception:
            self._cache = {}

    def get(self, key: str) -> Optional[str]:
        return self._cache.get(key)

    def set(self, key: str, value: str, expire: Optional[int] = None) -> None:
        try:
            if isinstance(self._cache, dict):
                self._cache[key] = value
            else:
                self._cache.set(key, value, expire=expire)
        except Exception:
            pass

    def delete(self, key: str) -> None:
        try:
            if isinstance(self._cache, dict):
                self._cache.pop(key, None)
            else:
                del self._cache[key]
        except Exception:
            pass


class PersistentCacheManager:
    """
    Port of Continue's SQLite WAL catalog (`tag_catalog` + `global_cache` + stale-lock recovery)
    paired with content-addressed artifact storage.
    """

    def __init__(
        self,
        db_path: str = ".workatom.index.sqlite",
        artifact_dir: str = ".workatom.artifacts.cache",
        backend: Optional[CacheBackend] = None,
    ):
        self.db_path = db_path
        self.backend = backend or DiskCacheBackend(artifact_dir)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS tag_catalog (
                    tag TEXT NOT NULL,
                    path TEXT NOT NULL,
                    mtime REAL NOT NULL,
                    content_hash TEXT NOT NULL,
                    cache_key TEXT NOT NULL,
                    last_updated REAL NOT NULL,
                    PRIMARY KEY (tag, path)
                );

                CREATE TABLE IF NOT EXISTS global_cache (
                    cache_key TEXT NOT NULL,
                    artifact_id TEXT NOT NULL,
                    tag TEXT NOT NULL,
                    PRIMARY KEY (cache_key, artifact_id, tag)
                );

                CREATE TABLE IF NOT EXISTS index_locks (
                    tag TEXT PRIMARY KEY,
                    owner_pid INTEGER NOT NULL,
                    updated_at REAL NOT NULL
                );
                """
            )

    @staticmethod
    def calculate_hash(text: str) -> str:
        """Continue-style SHA-256 over raw UTF-8 file text."""
        return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()

    # ---------------------------------------------------------
    # Crash-safe SQLite lock (5s heartbeat, 10s stale recovery)
    # ---------------------------------------------------------
    def acquire_index_lock(self, tag: str, stale_after_s: float = 10.0) -> bool:
        pid = os.getpid()
        now = time.time()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT owner_pid, updated_at FROM index_locks WHERE tag = ?", (tag,)).fetchone()
            if row is not None:
                if (now - float(row["updated_at"])) <= stale_after_s and int(row["owner_pid"]) != pid:
                    return False
            conn.execute(
                "INSERT OR REPLACE INTO index_locks (tag, owner_pid, updated_at) VALUES (?, ?, ?)",
                (tag, pid, now),
            )
            return True

    def refresh_index_lock(self, tag: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE index_locks SET updated_at = ? WHERE tag = ? AND owner_pid = ?",
                (time.time(), tag, os.getpid()),
            )

    def release_index_lock(self, tag: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM index_locks WHERE tag = ? AND owner_pid = ?", (tag, os.getpid()))

    # ---------------------------------------------------------
    # Catalog & Four-Way Reference Helpers
    # ---------------------------------------------------------
    def load_tag_catalog(self, tag: str) -> Dict[str, Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT path, mtime, content_hash, cache_key, last_updated FROM tag_catalog WHERE tag = ?",
                (tag,),
            ).fetchall()
            return {r["path"]: dict(r) for r in rows}

    def count_global_references(self, cache_key: str, artifact_id: str) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM global_cache WHERE cache_key = ? AND artifact_id = ?",
                (cache_key, artifact_id),
            ).fetchone()
            return int(row["cnt"]) if row else 0

    def has_other_tag_references(self, cache_key: str, artifact_id: str, exclude_tag: str) -> bool:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM global_cache WHERE cache_key = ? AND artifact_id = ? AND tag != ?",
                (cache_key, artifact_id, exclude_tag),
            ).fetchone()
            return (int(row["cnt"]) if row else 0) > 0

    def mark_complete(
        self,
        tag: str,
        artifact_id: str,
        path: str,
        result_type: str,
        mtime: float = 0.0,
        content_hash: str = "",
        cache_key: str = "",
        old_cache_key: str = "",
    ) -> None:
        """
        Continue's `markComplete` single-item atomic SQLite update:
        - `lastUpdated`: update mtime/last_updated only
        - `compute` / `addTag`: upsert `tag_catalog` and add `global_cache` reference
        - `removeTag`: remove tag reference from `tag_catalog` and `global_cache`
        - `delete`: remove tag reference and purge unreferenced artifact from `backend`
        """
        now = time.time()
        with self._lock, self._connect() as conn:
            if result_type == "lastUpdated":
                conn.execute(
                    "UPDATE tag_catalog SET mtime = ?, last_updated = ? WHERE tag = ? AND path = ?",
                    (mtime, now, tag, path),
                )
            elif result_type in ("compute", "addTag"):
                if old_cache_key and old_cache_key != cache_key:
                    conn.execute(
                        "DELETE FROM global_cache WHERE cache_key = ? AND artifact_id = ? AND tag = ?",
                        (old_cache_key, artifact_id, tag),
                    )
                conn.execute(
                    """
                    INSERT OR REPLACE INTO tag_catalog (tag, path, mtime, content_hash, cache_key, last_updated)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (tag, path, mtime, content_hash, cache_key, now),
                )
                conn.execute(
                    "INSERT OR IGNORE INTO global_cache (cache_key, artifact_id, tag) VALUES (?, ?, ?)",
                    (cache_key, artifact_id, tag),
                )
            elif result_type == "removeTag":
                conn.execute("DELETE FROM tag_catalog WHERE tag = ? AND path = ?", (tag, path))
                if old_cache_key:
                    conn.execute(
                        "DELETE FROM global_cache WHERE cache_key = ? AND artifact_id = ? AND tag = ?",
                        (old_cache_key, artifact_id, tag),
                    )
            elif result_type == "delete":
                conn.execute("DELETE FROM tag_catalog WHERE tag = ? AND path = ?", (tag, path))
                if old_cache_key:
                    conn.execute(
                        "DELETE FROM global_cache WHERE cache_key = ? AND artifact_id = ? AND tag = ?",
                        (old_cache_key, artifact_id, tag),
                    )
                    self.backend.delete(old_cache_key)

    # ---------------------------------------------------------
    # Artifact Get / Put
    # ---------------------------------------------------------
    def get_artifact(self, cache_key: str) -> Optional[Any]:
        raw = self.backend.get(cache_key)
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except Exception:
            return raw

    def put_artifact(self, cache_key: str, data: Any, expire: Optional[int] = None) -> None:
        serialized = data if isinstance(data, str) else json.dumps(data, sort_keys=True)
        self.backend.set(cache_key, serialized, expire=expire)


# Default singleton cache manager
cache_manager = PersistentCacheManager()