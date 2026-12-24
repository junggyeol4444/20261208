"""SQLite store for raw text data collected from the internet."""
import hashlib
import sqlite3
import time
from pathlib import Path


class DataStore:
    """Persistent store for raw text data."""

    def __init__(self, db_path="data.db"):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self._init_schema()

    def _init_schema(self):
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                url TEXT,
                title TEXT,
                content TEXT NOT NULL,
                sha256 TEXT UNIQUE,
                collected_at INTEGER NOT NULL,
                char_count INTEGER DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_docs_source ON documents(source);
            CREATE INDEX IF NOT EXISTS idx_docs_sha ON documents(sha256);
        """)
        self.conn.commit()

    def add_document(self, content, source, url=None, title=None):
        if not content or len(content) < 50:
            return None
        sha = hashlib.sha256(content.encode("utf-8")).hexdigest()
        try:
            cur = self.conn.execute(
                """INSERT INTO documents
                   (source, url, title, content, sha256, collected_at, char_count)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (source, url, title, content, sha, int(time.time()), len(content)),
            )
            self.conn.commit()
            return cur.lastrowid
        except sqlite3.IntegrityError:
            return None

    def get_documents(self, source=None, limit=1000, offset=0):
        q = "SELECT * FROM documents"
        params = []
        if source:
            q += " WHERE source = ?"
            params.append(source)
        q += " ORDER BY id LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        rows = self.conn.execute(q, params).fetchall()
        return [dict(r) for r in rows]

    def count(self, source=None):
        if source:
            return self.conn.execute(
                "SELECT COUNT(*) FROM documents WHERE source = ?", (source,)
            ).fetchone()[0]
        return self.conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]

    def stats(self):
        total = self.count()
        by_source = {}
        for row in self.conn.execute(
            "SELECT source, COUNT(*) as c FROM documents GROUP BY source"
        ):
            by_source[row["source"]] = row["c"]
        return {"total": total, "by_source": by_source}

    def close(self):
        self.conn.close()