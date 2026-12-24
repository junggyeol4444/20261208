"""SQLite 지식 저장소.

"외운다"의 핵심. 사실은 학습된 그대로 저장. 출처와 신뢰도 포함.
사실 질의에는 확률적 생성 안 씀.
"""
import sqlite3
import time
from pathlib import Path


class KnowledgeStore:
    """SQLite 기반 지식 저장소."""

    def __init__(self, db_path="knowledge.db"):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self._init_schema()

    def _init_schema(self):
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                subject TEXT NOT NULL,
                predicate TEXT NOT NULL,
                object TEXT NOT NULL,
                source TEXT,
                confidence REAL DEFAULT 0.5,
                timestamp INTEGER NOT NULL,
                UNIQUE(subject, predicate, object)
            );

            CREATE TABLE IF NOT EXISTS concepts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                kind TEXT,
                description TEXT,
                created_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS relations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                concept_a TEXT NOT NULL,
                relation TEXT NOT NULL,
                concept_b TEXT NOT NULL,
                confidence REAL DEFAULT 0.5,
                source TEXT,
                timestamp INTEGER NOT NULL,
                UNIQUE(concept_a, relation, concept_b)
            );

            CREATE TABLE IF NOT EXISTS experiences (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                source TEXT,
                timestamp INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS rules (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                pattern TEXT NOT NULL,
                action TEXT NOT NULL,
                confidence REAL DEFAULT 0.5,
                hits INTEGER DEFAULT 0,
                misses INTEGER DEFAULT 0,
                timestamp INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS goals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                description TEXT NOT NULL,
                priority REAL DEFAULT 0.5,
                status TEXT DEFAULT 'pending',
                created_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS qa_pairs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                source TEXT,
                confidence REAL DEFAULT 0.5,
                timestamp INTEGER NOT NULL,
                UNIQUE(question, answer)
            );

            CREATE INDEX IF NOT EXISTS idx_facts_subj ON facts(subject);
            CREATE INDEX IF NOT EXISTS idx_facts_obj ON facts(object);
            CREATE INDEX IF NOT EXISTS idx_facts_pred ON facts(predicate);
            CREATE INDEX IF NOT EXISTS idx_rel_a ON relations(concept_a);
            CREATE INDEX IF NOT EXISTS idx_rel_b ON relations(concept_b);
            CREATE INDEX IF NOT EXISTS idx_qa_q ON qa_pairs(question);
        """)
        self.conn.commit()

    def add_fact(self, subject, predicate, obj, source=None, confidence=0.5):
        now = int(time.time())
        self.conn.execute(
            """INSERT INTO facts (subject, predicate, object, source, confidence, timestamp)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(subject, predicate, object) DO UPDATE SET
                 confidence = (confidence + excluded.confidence) / 2.0,
                 source = excluded.source,
                 timestamp = excluded.timestamp""",
            (subject, predicate, obj, source, confidence, now),
        )
        self.conn.commit()

    def query_facts(self, subject=None, predicate=None, obj=None, min_confidence=0.0):
        q = "SELECT * FROM facts WHERE confidence >= ?"
        params = [min_confidence]
        if subject:
            q += " AND subject = ?"
            params.append(subject)
        if predicate:
            q += " AND predicate = ?"
            params.append(predicate)
        if obj:
            q += " AND object = ?"
            params.append(obj)
        q += " ORDER BY confidence DESC, timestamp DESC"
        rows = self.conn.execute(q, params).fetchall()
        return [dict(r) for r in rows]

    def find_contradictions(self):
        contradictions = []
        rows = self.conn.execute("""
            SELECT f1.subject, f1.object, f1.confidence as c1, f1.source as s1,
                   f2.confidence as c2, f2.source as s2
            FROM facts f1
            JOIN facts f2 ON f1.subject = f2.subject AND f1.object = f2.object
            WHERE f1.predicate = 'is' AND f2.predicate = 'is-not'
        """).fetchall()
        for r in rows:
            contradictions.append({
                "type": "is_vs_is_not",
                "subject": r["subject"],
                "object": r["object"],
                "fact1": {"predicate": "is", "confidence": r["c1"], "source": r["s1"]},
                "fact2": {"predicate": "is-not", "confidence": r["c2"], "source": r["s2"]},
            })
        rows = self.conn.execute("""
            SELECT f1.subject, f1.object, f1.confidence as c1, f1.source as s1,
                   f2.confidence as c2, f2.source as s2
            FROM facts f1
            JOIN facts f2 ON f1.subject = f2.subject AND f1.object = f2.object
            WHERE f1.predicate = 'has' AND f2.predicate = 'not-has'
        """).fetchall()
        for r in rows:
            contradictions.append({
                "type": "has_vs_not_has",
                "subject": r["subject"],
                "object": r["object"],
                "fact1": {"predicate": "has", "confidence": r["c1"], "source": r["s1"]},
                "fact2": {"predicate": "not-has", "confidence": r["c2"], "source": r["s2"]},
            })
        return contradictions

    def add_concept(self, name, kind="entity", description=None):
        now = int(time.time())
        self.conn.execute(
            """INSERT INTO concepts (name, kind, description, created_at)
               VALUES (?, ?, ?, ?)
               ON CONFLICT(name) DO NOTHING""",
            (name, kind, description, now),
        )
        self.conn.commit()

    def get_concept(self, name):
        row = self.conn.execute(
            "SELECT * FROM concepts WHERE name = ?", (name,)
        ).fetchone()
        return dict(row) if row else None

    def add_relation(self, concept_a, relation, concept_b, confidence=0.5, source=None):
        now = int(time.time())
        self.conn.execute(
            """INSERT INTO relations (concept_a, relation, concept_b, confidence, source, timestamp)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(concept_a, relation, concept_b) DO UPDATE SET
                 confidence = (confidence + excluded.confidence) / 2.0,
                 source = excluded.source,
                 timestamp = excluded.timestamp""",
            (concept_a, relation, concept_b, confidence, source, now),
        )
        self.conn.commit()

    def query_relations(self, concept_a=None, relation=None, concept_b=None):
        q = "SELECT * FROM relations WHERE 1=1"
        params = []
        if concept_a:
            q += " AND concept_a = ?"
            params.append(concept_a)
        if relation:
            q += " AND relation = ?"
            params.append(relation)
        if concept_b:
            q += " AND concept_b = ?"
            params.append(concept_b)
        q += " ORDER BY confidence DESC"
        rows = self.conn.execute(q, params).fetchall()
        return [dict(r) for r in rows]

    def add_experience(self, content, source=None):
        now = int(time.time())
        cur = self.conn.execute(
            "INSERT INTO experiences (content, source, timestamp) VALUES (?, ?, ?)",
            (content, source, now),
        )
        self.conn.commit()
        return cur.lastrowid

    def get_recent_experiences(self, limit=10):
        rows = self.conn.execute(
            "SELECT * FROM experiences ORDER BY timestamp DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]

    def add_rule(self, pattern, action, confidence=0.5):
        now = int(time.time())
        cur = self.conn.execute(
            "INSERT INTO rules (pattern, action, confidence, timestamp) VALUES (?, ?, ?, ?)",
            (pattern, action, confidence, now),
        )
        self.conn.commit()
        return cur.lastrowid

    def get_rules(self, min_confidence=0.3, limit=100):
        rows = self.conn.execute(
            "SELECT * FROM rules WHERE confidence >= ? ORDER BY confidence DESC LIMIT ?",
            (min_confidence, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def add_goal(self, description, priority=0.5):
        now = int(time.time())
        cur = self.conn.execute(
            "INSERT INTO goals (description, priority, created_at) VALUES (?, ?, ?)",
            (description, priority, now),
        )
        self.conn.commit()
        return cur.lastrowid

    def get_pending_goals(self, limit=10):
        rows = self.conn.execute(
            "SELECT * FROM goals WHERE status = 'pending' ORDER BY priority DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def complete_goal(self, goal_id):
        self.conn.execute("UPDATE goals SET status = 'done' WHERE id = ?", (goal_id,))
        self.conn.commit()

    def add_qa_pair(self, question, answer, source=None, confidence=0.5):
        """Q&A 쌍 저장. 중복 시 신뢰도 평균."""
        now = int(time.time())
        try:
            self.conn.execute(
                """INSERT INTO qa_pairs (question, answer, source, confidence, timestamp)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(question, answer) DO UPDATE SET
                     confidence = (confidence + excluded.confidence) / 2.0,
                     source = excluded.source,
                     timestamp = excluded.timestamp""",
                (question, answer, source, confidence, now),
            )
            self.conn.commit()
            return True
        except Exception:
            return False

    def query_qa_pairs(self, question=None, limit=100):
        q = "SELECT * FROM qa_pairs WHERE 1=1"
        params = []
        if question:
            q += " AND question = ?"
            params.append(question)
        q += " ORDER BY confidence DESC, timestamp DESC LIMIT ?"
        params.append(limit)
        rows = self.conn.execute(q, params).fetchall()
        return [dict(r) for r in rows]

    def find_qa_by_keywords(self, keywords, limit=5):
        """키워드로 Q&A 쌍 찾기. LIKE 매칭."""
        if not keywords:
            return []
        filtered = [kw for kw in keywords if kw and len(kw) >= 2]
        if not filtered:
            return []
        escaped = []
        for kw in filtered:
            e = kw.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            escaped.append(e)
        conditions = " OR ".join(["question LIKE ? ESCAPE '\\'" for _ in escaped])
        params = [f"%{kw}%" for kw in escaped]
        params.append(limit)
        rows = self.conn.execute(
            f"SELECT * FROM qa_pairs WHERE {conditions} ORDER BY confidence DESC LIMIT ?",
            params,
        ).fetchall()
        return [dict(r) for r in rows]

    def stats(self):
        return {
            "facts": self.conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0],
            "concepts": self.conn.execute("SELECT COUNT(*) FROM concepts").fetchone()[0],
            "relations": self.conn.execute("SELECT COUNT(*) FROM relations").fetchone()[0],
            "experiences": self.conn.execute("SELECT COUNT(*) FROM experiences").fetchone()[0],
            "rules": self.conn.execute("SELECT COUNT(*) FROM rules").fetchone()[0],
            "goals_pending": self.conn.execute(
                "SELECT COUNT(*) FROM goals WHERE status='pending'"
            ).fetchone()[0],
            "goals_done": self.conn.execute(
                "SELECT COUNT(*) FROM goals WHERE status='done'"
            ).fetchone()[0],
            "qa_pairs": self.conn.execute("SELECT COUNT(*) FROM qa_pairs").fetchone()[0],
        }

    def close(self):
        self.conn.close()