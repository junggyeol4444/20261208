"""Causal reasoning — 인과 관계 학습 및 추론."""
import sqlite3
import time
from pathlib import Path


class CausalGraph:
    """인과 관계 그래프: A가 B를 일으킨다."""

    def __init__(self, db_path="causal.db"):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self._init_schema()

    def _init_schema(self):
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS causal_edges (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                cause TEXT NOT NULL,
                effect TEXT NOT NULL,
                strength REAL DEFAULT 0.5,
                evidence_count INTEGER DEFAULT 1,
                source TEXT,
                timestamp INTEGER NOT NULL,
                UNIQUE(cause, effect)
            );
            CREATE INDEX IF NOT EXISTS idx_cause ON causal_edges(cause);
            CREATE INDEX IF NOT EXISTS idx_effect ON causal_edges(effect);
        """)
        self.conn.commit()

    def add_causal(self, cause, effect, strength=0.5, source=None):
        """인과 관계 추가. 중복 시 신뢰도 평균."""
        now = int(time.time())
        self.conn.execute("""
            INSERT INTO causal_edges (cause, effect, strength, source, timestamp)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(cause, effect) DO UPDATE SET
                strength = (strength * evidence_count + excluded.strength) / (evidence_count + 1),
                evidence_count = evidence_count + 1,
                source = excluded.source,
                timestamp = excluded.timestamp
        """, (cause, effect, strength, source, now))
        self.conn.commit()

    def get_effects(self, cause):
        """원인 → 결과."""
        rows = self.conn.execute(
            "SELECT * FROM causal_edges WHERE cause = ? ORDER BY strength DESC",
            (cause,)
        ).fetchall()
        return [dict(r) for r in rows]

    def get_causes(self, effect):
        """결과 → 원인."""
        rows = self.conn.execute(
            "SELECT * FROM causal_edges WHERE effect = ? ORDER BY strength DESC",
            (effect,)
        ).fetchall()
        return [dict(r) for r in rows]

    def trace_chain(self, cause, max_depth=5):
        """인과 사슬 추적: A → B → C ..."""
        visited = {cause}
        result = []
        queue = [(cause, 0, 1.0)]

        while queue:
            current, depth, conf = queue.pop(0)
            if depth >= max_depth:
                continue
            for edge in self.get_effects(current):
                effect = edge["effect"]
                if effect in visited:
                    continue
                visited.add(effect)
                combined = conf * edge["strength"]
                result.append({
                    "effect": effect,
                    "depth": depth + 1,
                    "confidence": round(combined, 4),
                    "path": f"{cause} → ... → {effect}",
                })
                queue.append((effect, depth + 1, combined))

        return result

    def find_root_causes(self, effect, max_depth=5):
        """결과의 근본 원인 찾기."""
        visited = {effect}
        result = []
        queue = [(effect, 0, 1.0)]

        while queue:
            current, depth, conf = queue.pop(0)
            if depth >= max_depth:
                continue
            causes = self.get_causes(current)
            if not causes and depth > 0:
                result.append({
                    "root_cause": current,
                    "depth": depth,
                    "confidence": round(conf, 4),
                })
            for edge in causes:
                cause = edge["cause"]
                if cause in visited:
                    continue
                visited.add(cause)
                combined = conf * edge["strength"]
                queue.append((cause, depth + 1, combined))

        return result

    def counterfactual(self, cause, effect):
        """반사실적 추론: 'cause가 없었다면 effect는?'"""
        direct = self.conn.execute(
            "SELECT * FROM causal_edges WHERE cause = ? AND effect = ?",
            (cause, effect)
        ).fetchone()

        if direct:
            return {
                "would_happen": False,
                "confidence": round(direct["strength"], 4),
                "reason": f"{cause}가 없으면 {effect}도 없을 가능성",
            }

        chain = self.trace_chain(cause)
        for item in chain:
            if item["effect"] == effect:
                return {
                    "would_happen": False,
                    "confidence": item["confidence"],
                    "reason": f"{cause} → ... → {effect} 사슬",
                }

        return {
            "would_happen": None,
            "confidence": 0.0,
            "reason": "인과 관계를 찾을 수 없음",
        }

    def stats(self):
        total = self.conn.execute("SELECT COUNT(*) FROM causal_edges").fetchone()[0]
        return {"total_edges": total}

    def close(self):
        self.conn.close()