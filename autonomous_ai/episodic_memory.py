"""Episodic memory — 대화 경험을 중요도와 함께 저장."""
import json
import math
import re
import sqlite3
import time
from pathlib import Path


class EpisodicMemory:
    """인간의 에피소딕 기억: 대화를 중요도·감정·시간으로 저장."""

    def __init__(self, db_path="episodes.db"):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self._init_schema()

    def _init_schema(self):
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp INTEGER NOT NULL,
                user_text TEXT NOT NULL,
                jarvis_text TEXT NOT NULL,
                importance REAL DEFAULT 0.5,
                emotion TEXT DEFAULT 'neutral',
                topics TEXT,
                recalled_count INTEGER DEFAULT 0,
                last_recalled INTEGER DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_ep_time ON episodes(timestamp);
            CREATE INDEX IF NOT EXISTS idx_ep_imp ON episodes(importance);
        """)
        self.conn.commit()

    def record(self, user_text, jarvis_text, importance=None, emotion="neutral"):
        if importance is None:
            importance = self._estimate_importance(user_text, jarvis_text)
        topics = self._extract_topics(user_text)
        now = int(time.time())
        cur = self.conn.execute(
            """INSERT INTO episodes
               (timestamp, user_text, jarvis_text, importance, emotion, topics)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (now, user_text, jarvis_text, importance, emotion,
             json.dumps(topics, ensure_ascii=False)),
        )
        self.conn.commit()
        return cur.lastrowid

    def _estimate_importance(self, user_text, jarvis_text):
        score = 0.3
        if len(user_text) > 30:
            score += 0.1
        if "?" in user_text:
            score += 0.15
        if any(w in user_text for w in ("기억", "잊지", "중요", "꼭")):
            score += 0.3
        if len(jarvis_text) > 100:
            score += 0.1
        return min(1.0, score)

    def _extract_topics(self, text):
        words = re.findall(r"[가-힣A-Za-z]{2,}", text)
        return list(set(words))[:10]

    def recall_recent(self, limit=10):
        rows = self.conn.execute(
            "SELECT * FROM episodes ORDER BY timestamp DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]

    def recall_important(self, limit=10):
        rows = self.conn.execute(
            """SELECT * FROM episodes
               ORDER BY importance DESC, timestamp DESC LIMIT ?""",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def recall_about(self, topic, limit=5):
        rows = self.conn.execute(
            """SELECT * FROM episodes
               WHERE topics LIKE ?
               ORDER BY importance DESC, timestamp DESC LIMIT ?""",
            (f"%{topic}%", limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def decay(self, half_life_days=7.0):
        now = int(time.time())
        half_life_sec = half_life_days * 86400
        rows = self.conn.execute(
            "SELECT id, timestamp, importance FROM episodes"
        ).fetchall()
        for r in rows:
            age = now - r["timestamp"]
            decay_factor = math.exp(-age / half_life_sec)
            new_imp = r["importance"] * (0.5 + 0.5 * decay_factor)
            self.conn.execute(
                "UPDATE episodes SET importance = ? WHERE id = ?",
                (new_imp, r["id"]),
            )
        self.conn.commit()

    def stats(self):
        total = self.conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
        avg_imp = self.conn.execute(
            "SELECT AVG(importance) FROM episodes"
        ).fetchone()[0] or 0
        return {"total": total, "avg_importance": round(avg_imp, 3)}

    def close(self):
        self.conn.close()