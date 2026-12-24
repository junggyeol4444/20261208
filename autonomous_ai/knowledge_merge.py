"""Knowledge merge — 여러 지식베이스 병합."""
import sqlite3
import time


class KnowledgeMerger:
    """지식 병합: 다른 지식베이스의 사실/개념/QA를 합침."""

    def __init__(self, target_knowledge):
        self.target = target_knowledge
        self.merge_log = []

    def merge_from_db(self, source_db_path, conflict_resolution="average"):
        """다른 DB에서 병합."""
        try:
            source = sqlite3.connect(source_db_path)
            source.row_factory = sqlite3.Row
        except Exception as e:
            return {"error": str(e)}

        stats = {
            "facts_added": 0,
            "facts_merged": 0,
            "concepts_added": 0,
            "qa_added": 0,
            "conflicts": 0,
        }

        # 1. 사실 병합
        try:
            rows = source.execute("SELECT * FROM facts").fetchall()
            for r in rows:
                existing = self.target.query_facts(
                    subject=r["subject"],
                    predicate=r["predicate"],
                    obj=r["object"],
                )
                if existing:
                    stats["facts_merged"] += 1
                    if conflict_resolution == "average":
                        old_conf = existing[0]["confidence"]
                        new_conf = (old_conf + r["confidence"]) / 2
                        self.target.conn.execute(
                            """UPDATE facts SET confidence = ?
                               WHERE subject = ? AND predicate = ? AND object = ?""",
                            (new_conf, r["subject"], r["predicate"], r["object"])
                        )
                    elif conflict_resolution == "max":
                        new_conf = max(existing[0]["confidence"], r["confidence"])
                        self.target.conn.execute(
                            """UPDATE facts SET confidence = ?
                               WHERE subject = ? AND predicate = ? AND object = ?""",
                            (new_conf, r["subject"], r["predicate"], r["object"])
                        )
                    stats["conflicts"] += 1
                else:
                    self.target.add_fact(
                        r["subject"], r["predicate"], r["object"],
                        source=r["source"] or "merge",
                        confidence=r["confidence"],
                    )
                    stats["facts_added"] += 1
        except Exception:
            pass

        # 2. 개념 병합
        try:
            rows = source.execute("SELECT * FROM concepts").fetchall()
            for r in rows:
                if not self.target.get_concept(r["name"]):
                    self.target.add_concept(
                        r["name"], kind=r["kind"],
                        description=r["description"],
                    )
                    stats["concepts_added"] += 1
        except Exception:
            pass

        # 3. QA 병합
        try:
            rows = source.execute("SELECT * FROM qa_pairs").fetchall()
            for r in rows:
                existing = self.target.query_qa_pairs(
                    question=r["question"], limit=1
                )
                if not existing:
                    self.target.add_qa_pair(
                        r["question"], r["answer"],
                        source=r["source"] or "merge",
                        confidence=r["confidence"],
                    )
                    stats["qa_added"] += 1
        except Exception:
            pass

        source.close()
        self.target.conn.commit()

        result = {
            "source_db": source_db_path,
            "stats": stats,
            "timestamp": int(time.time()),
        }
        self.merge_log.append(result)
        return result

    def merge_multiple(self, db_paths, conflict_resolution="average"):
        """여러 DB 병합."""
        results = []
        for path in db_paths:
            r = self.merge_from_db(path, conflict_resolution=conflict_resolution)
            results.append(r)
        return {
            "merged_dbs": len(results),
            "details": results,
        }

    def deduplicate_facts(self):
        """중복 사실 정리 (신뢰도 평균)."""
        rows = self.target.conn.execute("""
            SELECT subject, predicate, object, COUNT(*) as c
            FROM facts
            GROUP BY subject, predicate, object
            HAVING c > 1
        """).fetchall()

        removed = 0
        for r in rows:
            facts = self.target.conn.execute(
                """SELECT id, confidence FROM facts
                   WHERE subject = ? AND predicate = ? AND object = ?
                   ORDER BY confidence DESC""",
                (r["subject"], r["predicate"], r["object"])
            ).fetchall()

            if len(facts) > 1:
                for f in facts[1:]:
                    self.target.conn.execute(
                        "DELETE FROM facts WHERE id = ?", (f["id"],)
                    )
                    removed += 1

        self.target.conn.commit()
        return {"removed": removed}

    def stats(self):
        return {
            "total_merges": len(self.merge_log),
            "recent": self.merge_log[-1] if self.merge_log else None,
        }