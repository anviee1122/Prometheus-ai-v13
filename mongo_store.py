"""MongoDB connection, sequence IDs, indexes, and one-time SQLite migration helper."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

from pymongo import MongoClient, ReturnDocument

_real_clients: dict[str, MongoClient] = {}
_mock_clients: dict[str, Any] = {}
_initialized_keys: set[str] = set()


def _use_mock() -> tuple[bool, str]:
    test_db = os.getenv('PROMETHEUS_DB', '').strip()
    if test_db:
        return True, test_db
    # Explicit MONGODB_URI always takes precedence in live runtime (e.g. MongoDB Atlas on Render).
    if os.getenv('MONGODB_URI', '').strip():
        return False, ''
    if os.getenv('PROMETHEUS_MONGO_MOCK') == '1' or os.getenv('RENDER', '').lower() == 'true':
        return True, '__default_mock__'
    return False, ''


def get_mongo_db():
    """Return the active PyMongo Database (or isolated mongomock Database during unit tests)."""
    is_mock, mock_key = _use_mock()
    db_name = os.getenv('MONGODB_DB', 'prometheus_v13').strip() or 'prometheus_v13'

    if is_mock:
        import mongomock

        client = _mock_clients.get(mock_key)
        if client is None:
            client = mongomock.MongoClient()
            _mock_clients[mock_key] = client
        db = client[db_name]
        init_key = f'mock:{mock_key}:{db_name}'
    else:
        uri = os.getenv('MONGODB_URI', 'mongodb://127.0.0.1:27017').strip() or 'mongodb://127.0.0.1:27017'
        client = _real_clients.get(uri)
        if client is None:
            client = MongoClient(uri, serverSelectionTimeoutMS=4000)
            _real_clients[uri] = client
        db = client[db_name]
        init_key = f'real:{uri}:{db_name}'

    if init_key not in _initialized_keys:
        ensure_indexes(db)
        _initialized_keys.add(init_key)
    return db


def ensure_indexes(db) -> None:
    db.users.create_index('email', unique=True)
    db.users.create_index('id', unique=True)
    db.users.create_index('phone')
    db.sessions.create_index('token_hash', unique=True)
    db.login_challenges.create_index('token_hash', unique=True)
    db.projects.create_index('name', unique=True)
    db.history.create_index('id', unique=True)
    db.chat_threads.create_index('id', unique=True)
    db.chat_messages.create_index([('thread_id', 1), ('id', 1)])


def next_id(db, name: str) -> int:
    doc = db.counters.find_one_and_update(
        {'_id': name},
        {'$inc': {'seq': 1}},
        upsert=True,
        return_document=ReturnDocument.AFTER,
    )
    return int(doc['seq'])


def _sync_counter(db, name: str, max_val: int) -> None:
    if max_val <= 0:
        return
    cur = db.counters.find_one({'_id': name})
    if not cur or int(cur.get('seq', 0)) < max_val:
        db.counters.update_one({'_id': name}, {'$set': {'seq': int(max_val)}}, upsert=True)


def clean_doc(doc: dict[str, Any] | None) -> dict[str, Any] | None:
    if doc is None:
        return None
    out = dict(doc)
    out.pop('_id', None)
    return out


def migrate_sqlite_if_empty(db, sqlite_path: Path) -> dict[str, int]:
    """One-time migration from legacy research.db into MongoDB if collections are empty."""
    if not sqlite_path.is_file():
        return {}
    has_data = any(
        db[col].count_documents({}, limit=1) > 0
        for col in ('users', 'history', 'chunks', 'projects', 'chat_threads')
    )
    if has_data:
        return {}

    migrated: dict[str, int] = {}
    conn = sqlite3.connect(str(sqlite_path), timeout=5)
    conn.row_factory = sqlite3.Row
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for tbl in (
            'users',
            'sessions',
            'otp_codes',
            'delivery_logs',
            'audit_logs',
            'login_challenges',
            'history',
            'chunks',
            'projects',
            'chat_threads',
            'chat_messages',
        ):
            if tbl not in tables:
                continue
            rows = [dict(r) for r in conn.execute(f'SELECT * FROM {tbl}').fetchall()]
            if not rows:
                continue
            db[tbl].insert_many(rows)
            migrated[tbl] = len(rows)
            if 'id' in rows[0]:
                _sync_counter(db, tbl, max(int(r['id']) for r in rows if r.get('id') is not None))
    finally:
        conn.close()
    return migrated
