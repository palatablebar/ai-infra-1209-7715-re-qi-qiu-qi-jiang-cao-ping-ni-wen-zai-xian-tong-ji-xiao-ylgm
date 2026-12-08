"""草坪精排持久化存储：SQLite WAL 事务、乐观锁校验、缓存失效表与原子快照导出。"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


class StaleVersionError(RuntimeError):
    """当提交的期望版本号落后于存储内当前版本号时抛出。"""

    def __init__(self, entity: str, expected: int, actual: int) -> None:
        self.entity = entity
        self.expected = expected
        self.actual = actual
        super().__init__(
            f"乐观锁版本冲突({entity}): expected={expected}, actual={actual}"
        )


class StorageWriteError(OSError):
    """当本地目录或数据库文件不可写时抛出。"""


def compute_canonical_digest(payload: dict[str, Any]) -> str:
    """对策略或配置字典生成规范化 SHA-256 摘要。"""
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class MeadowLedgerStore:
    """管理策略版本、模块缓存指纹与草坪终排审计账本的 SQLite 存储。"""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._memory_fallback = False
        self._mem_conn: sqlite3.Connection | None = None
        self._ensure_schema()

    @property
    def is_memory_fallback(self) -> bool:
        return self._memory_fallback

    def _ensure_parent_writable(self) -> None:
        parent = self.db_path.parent
        if parent.exists() and not parent.is_dir():
            raise StorageWriteError(f"数据库父路径被普通文件占用: {parent}")
        try:
            parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise StorageWriteError(f"无法创建数据库目录 {parent}: {exc}") from exc
        if self.db_path.exists() and self.db_path.is_dir():
            raise StorageWriteError(f"数据库路径指向目录而非文件: {self.db_path}")

    def _open_conn(self) -> sqlite3.Connection:
        if self._memory_fallback:
            if self._mem_conn is None:
                self._mem_conn = sqlite3.connect(":memory:", check_same_thread=False)
                self._mem_conn.row_factory = sqlite3.Row
            return self._mem_conn
        self._ensure_parent_writable()
        try:
            conn = sqlite3.connect(str(self.db_path), timeout=10.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            return conn
        except sqlite3.Error as exc:
            raise StorageWriteError(f"无法打开 SQLite 数据库 {self.db_path}: {exc}") from exc

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        conn = self._open_conn()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            if not self._memory_fallback:
                conn.close()

    def _ensure_schema(self) -> None:
        try:
            with self.transaction() as conn:
                self._init_tables(conn)
        except StorageWriteError:
            self._memory_fallback = True
            with self.transaction() as conn:
                self._init_tables(conn)

    @staticmethod
    def _init_tables(conn: sqlite3.Connection) -> None:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS policy_editions (
                policy_id TEXT PRIMARY KEY,
                version INTEGER NOT NULL,
                config_hash TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS module_cache_state (
                module_name TEXT PRIMARY KEY,
                active_config_hash TEXT NOT NULL,
                valid INTEGER NOT NULL,
                cache_payload_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS dispatch_journal (
                dispatch_id TEXT PRIMARY KEY,
                pilot_id TEXT NOT NULL,
                policy_id TEXT NOT NULL,
                policy_version INTEGER NOT NULL,
                config_hash TEXT NOT NULL,
                status TEXT NOT NULL,
                invalidated INTEGER NOT NULL DEFAULT 0,
                result_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )

    def get_policy(self, policy_id: str) -> dict[str, Any] | None:
        conn = self._open_conn()
        try:
            row = conn.execute(
                "SELECT policy_id, version, config_hash, payload_json, updated_at "
                "FROM policy_editions WHERE policy_id = ?",
                (policy_id,),
            ).fetchone()
            if row is None:
                return None
            payload = json.loads(row["payload_json"])
            return {
                "policy_id": row["policy_id"],
                "version": int(row["version"]),
                "config_hash": row["config_hash"],
                "payload": payload,
                "updated_at": row["updated_at"],
            }
        finally:
            if not self._memory_fallback:
                conn.close()

    def save_policy_optimistic(
        self,
        policy_id: str,
        payload: dict[str, Any],
        expected_version: int | None,
        downstream_modules: tuple[str, ...],
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT version, config_hash FROM policy_editions WHERE policy_id = ?",
                (policy_id,),
            ).fetchone()
            if row is None:
                if expected_version not in (None, 0):
                    raise StaleVersionError(policy_id, int(expected_version), 0)
                next_version = 1
            else:
                current_ver = int(row["version"])
                if expected_version is None or expected_version != current_ver:
                    raise StaleVersionError(
                        policy_id,
                        -1 if expected_version is None else int(expected_version),
                        current_ver,
                    )
                next_version = current_ver + 1

            normalized = dict(payload)
            normalized["policy_id"] = policy_id
            normalized["version"] = next_version
            config_hash = compute_canonical_digest(normalized)
            serialized = json.dumps(normalized, ensure_ascii=False, sort_keys=True)
            conn.execute(
                """
                INSERT INTO policy_editions (policy_id, version, config_hash, payload_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(policy_id) DO UPDATE SET
                    version = excluded.version,
                    config_hash = excluded.config_hash,
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (policy_id, next_version, config_hash, serialized, now),
            )
            for mod in downstream_modules:
                conn.execute(
                    """
                    INSERT INTO module_cache_state (module_name, active_config_hash, valid, cache_payload_json, updated_at)
                    VALUES (?, ?, 0, '{}', ?)
                    ON CONFLICT(module_name) DO UPDATE SET
                        valid = 0,
                        updated_at = excluded.updated_at
                    """,
                    (mod, config_hash, now),
                )
            conn.execute(
                "UPDATE dispatch_journal SET invalidated = 1 WHERE policy_id = ? AND config_hash != ?",
                (policy_id, config_hash),
            )
            return {
                "policy_id": policy_id,
                "version": next_version,
                "config_hash": config_hash,
                "payload": normalized,
                "updated_at": now,
                "invalidated_modules": list(downstream_modules),
            }

    def read_module_cache(self, module_name: str, expected_hash: str) -> dict[str, Any] | None:
        conn = self._open_conn()
        try:
            row = conn.execute(
                "SELECT active_config_hash, valid, cache_payload_json FROM module_cache_state WHERE module_name = ?",
                (module_name,),
            ).fetchone()
            if row is None:
                return None
            if int(row["valid"]) != 1 or row["active_config_hash"] != expected_hash:
                return None
            return json.loads(row["cache_payload_json"])
        finally:
            if not self._memory_fallback:
                conn.close()

    def write_module_cache(self, module_name: str, config_hash: str, payload: dict[str, Any]) -> None:
        now = utc_now_iso()
        serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO module_cache_state (module_name, active_config_hash, valid, cache_payload_json, updated_at)
                VALUES (?, ?, 1, ?, ?)
                ON CONFLICT(module_name) DO UPDATE SET
                    active_config_hash = excluded.active_config_hash,
                    valid = 1,
                    cache_payload_json = excluded.cache_payload_json,
                    updated_at = excluded.updated_at
                """,
                (module_name, config_hash, serialized, now),
            )

    def list_module_cache_states(self) -> list[dict[str, Any]]:
        conn = self._open_conn()
        try:
            rows = conn.execute(
                "SELECT module_name, active_config_hash, valid, updated_at FROM module_cache_state ORDER BY module_name"
            ).fetchall()
            return [
                {
                    "module_name": r["module_name"],
                    "active_config_hash": r["active_config_hash"],
                    "valid": bool(r["valid"]),
                    "updated_at": r["updated_at"],
                }
                for r in rows
            ]
        finally:
            if not self._memory_fallback:
                conn.close()

    def record_dispatch(
        self,
        dispatch_id: str,
        pilot_id: str,
        policy_id: str,
        policy_version: int,
        config_hash: str,
        status: str,
        result_payload: dict[str, Any],
    ) -> dict[str, Any]:
        now = utc_now_iso()
        serialized = json.dumps(result_payload, ensure_ascii=False, sort_keys=True)
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO dispatch_journal (
                    dispatch_id, pilot_id, policy_id, policy_version, config_hash, status, invalidated, result_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?)
                ON CONFLICT(dispatch_id) DO UPDATE SET
                    pilot_id = excluded.pilot_id,
                    policy_id = excluded.policy_id,
                    policy_version = excluded.policy_version,
                    config_hash = excluded.config_hash,
                    status = excluded.status,
                    invalidated = 0,
                    result_json = excluded.result_json,
                    created_at = excluded.created_at
                """,
                (dispatch_id, pilot_id, policy_id, policy_version, config_hash, status, serialized, now),
            )
        return {
            "dispatch_id": dispatch_id,
            "pilot_id": pilot_id,
            "policy_id": policy_id,
            "policy_version": policy_version,
            "config_hash": config_hash,
            "status": status,
            "invalidated": False,
            "created_at": now,
        }

    def list_dispatches(self, limit: int = 50) -> list[dict[str, Any]]:
        conn = self._open_conn()
        try:
            rows = conn.execute(
                "SELECT dispatch_id, pilot_id, policy_id, policy_version, config_hash, status, invalidated, result_json, created_at "
                "FROM dispatch_journal ORDER BY created_at DESC, dispatch_id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                out.append(
                    {
                        "dispatch_id": r["dispatch_id"],
                        "pilot_id": r["pilot_id"],
                        "policy_id": r["policy_id"],
                        "policy_version": int(r["policy_version"]),
                        "config_hash": r["config_hash"],
                        "status": r["status"],
                        "invalidated": bool(r["invalidated"]),
                        "result": json.loads(r["result_json"]),
                        "created_at": r["created_at"],
                    }
                )
            return out
        finally:
            if not self._memory_fallback:
                conn.close()

    def atomic_export_json(self, target_path: str | Path, data: dict[str, Any]) -> dict[str, Any]:
        dest = Path(target_path)
        parent = dest.parent
        if parent.exists() and not parent.is_dir():
            return {
                "persisted": False,
                "fallback_reason": "STORAGE_FALLBACK_MEMORY",
                "detail": f"导出目标父路径不是目录: {parent}",
            }
        try:
            parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=".meadow_", suffix=".tmp", dir=str(parent))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(data, fh, ensure_ascii=False, indent=2)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_name, dest)
            except Exception:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
                raise
            return {"persisted": True, "path": str(dest), "fallback_reason": None}
        except OSError as exc:
            return {
                "persisted": False,
                "fallback_reason": "STORAGE_FALLBACK_MEMORY",
                "detail": str(exc),
            }
