"""Fact cross-verifier — 사실 교차 검증.

껍데기 탈출 7단계 + 8단계 리팩토링.

변경:
- jarvis_ref 대신 knowledge, data 직접 받음
- AutonomyLoop에서 사용 가능하도록
"""
import time


class FactCrossVerifier:
    """사실 교차 검증기."""

    def __init__(self, knowledge, data):
        self.knowledge = knowledge
        self.data = data
        self.verification_log = []

    # ============================================================
    # 단일 사실 검증
    # ============================================================

    def verify_fact(self, subject, predicate, obj):
        """단일 사실 검증: 지지 문서 수 확인."""
        kb_facts = self.knowledge.query_facts(
            subject=subject, predicate=predicate, obj=obj
        )
        if not kb_facts:
            return {"verified": False, "reason": "not_in_kb"}

        current_conf = kb_facts[0]["confidence"]

        try:
            docs = self.data.conn.execute(
                """SELECT id FROM documents
                   WHERE content LIKE ? AND content LIKE ?""",
                (f"%{subject}%", f"%{obj}%"),
            ).fetchall()
            supporting_docs = len(docs)
        except Exception:
            supporting_docs = 0

        if supporting_docs >= 2:
            new_conf = min(1.0, current_conf + 0.1)
            action = "corroborated"
        elif supporting_docs == 1:
            new_conf = current_conf
            action = "single_source"
        else:
            new_conf = max(0.1, current_conf - 0.2)
            action = "unsupported"

        if new_conf != current_conf:
            self.knowledge.conn.execute(
                """UPDATE facts SET confidence = ?
                   WHERE subject = ? AND predicate = ? AND object = ?""",
                (new_conf, subject, predicate, obj),
            )
            self.knowledge.conn.commit()

        result = {
            "verified": True,
            "action": action,
            "supporting_docs": supporting_docs,
            "old_confidence": round(current_conf, 3),
            "new_confidence": round(new_conf, 3),
            "timestamp": int(time.time()),
        }
        self.verification_log.append(result)
        return result

    # ============================================================
    # 낮은 신뢰도 사실 검증
    # ============================================================

    def verify_low_confidence_facts(self, limit=5):
        """낮은 신뢰도 사실들 교차 검증."""
        rows = self.knowledge.conn.execute(
            """SELECT subject, predicate, object, confidence, source
               FROM facts WHERE confidence < 0.5
               ORDER BY confidence ASC LIMIT ?""",
            (limit,),
        ).fetchall()

        results = []
        for r in rows:
            result = self.verify_fact(
                r["subject"], r["predicate"], r["object"]
            )
            results.append({
                "fact": {
                    "subject": r["subject"],
                    "predicate": r["predicate"],
                    "object": r["object"],
                },
                "result": result,
            })

        return {
            "verified_count": len(results),
            "results": results,
        }

    # ============================================================
    # 지지 문서 없는 사실 찾기
    # ============================================================

    def detect_unsupported_facts(self, limit=10):
        """지지 문서가 없는 사실 찾기."""
        rows = self.knowledge.conn.execute(
            """SELECT subject, predicate, object, confidence
               FROM facts WHERE confidence < 0.6 LIMIT ?""",
            (limit,),
        ).fetchall()

        unsupported = []
        for r in rows:
            try:
                docs = self.data.conn.execute(
                    """SELECT id FROM documents
                       WHERE content LIKE ? AND content LIKE ?""",
                    (f"%{r['subject']}%", f"%{r['object']}%"),
                ).fetchall()
                if len(docs) == 0:
                    unsupported.append({
                        "subject": r["subject"],
                        "predicate": r["predicate"],
                        "object": r["object"],
                        "confidence": r["confidence"],
                    })
            except Exception:
                continue

        return unsupported

    # ============================================================
    # 통계
    # ============================================================

    def stats(self):
        total = len(self.verification_log)
        if total == 0:
            return {
                "total_verifications": 0,
                "by_action": {},
                "recent": None,
            }
        by_action = {}
        for v in self.verification_log:
            a = v.get("action", "unknown")
            by_action[a] = by_action.get(a, 0) + 1
        return {
            "total_verifications": total,
            "by_action": by_action,
            "recent": self.verification_log[-1],
        }