"""Belief revision — AGM-style belief revision on contradictions."""
import time


class BeliefRevisionEngine:
    """모순 발생 시 어떤 믿음을 유지할지 결정."""

    SOURCE_PRIORITY = {
        "user_correction": 4,
        "user": 3,
        "wikipedia": 2,
        "autonomy": 1,
        "local_kb": 2,
    }

    def __init__(self, knowledge, graph):
        self.knowledge = knowledge
        self.graph = graph
        self.revision_log = []

    def revise(self, subject, predicate, obj, source="user", confidence=0.9):
        """새 사실 추가 + 모순 해결."""
        contradictions = self._find_contradictions(subject, predicate, obj)

        if not contradictions:
            self.knowledge.add_fact(subject, predicate, obj, source=source, confidence=confidence)
            return {"action": "added", "contradictions_resolved": 0}

        actions = []
        for c in contradictions:
            old_conf = c["confidence"]
            old_source = c["source"]

            if confidence > old_conf:
                self._lower_confidence(c["id"], factor=0.2)
                actions.append({"action": "lowered", "fact_id": c["id"],
                                "reason": f"new higher ({confidence} > {old_conf})"})
            elif confidence < old_conf:
                actions.append({"action": "kept_old", "fact_id": c["id"],
                                "reason": f"old higher ({old_conf} > {confidence})"})
            else:
                new_prio = self.SOURCE_PRIORITY.get(source, 0)
                old_prio = self.SOURCE_PRIORITY.get(old_source, 0)
                if new_prio > old_prio:
                    self._lower_confidence(c["id"], factor=0.3)
                    actions.append({"action": "lowered_by_source", "fact_id": c["id"],
                                    "reason": f"source priority {source} > {old_source}"})
                else:
                    actions.append({"action": "kept_old_by_source", "fact_id": c["id"],
                                    "reason": f"source priority {old_source} >= {source}"})

        self.knowledge.add_fact(subject, predicate, obj, source=source, confidence=confidence)

        self.revision_log.append({
            "timestamp": int(time.time()),
            "new_fact": {"subject": subject, "predicate": predicate, "object": obj},
            "actions": actions,
        })
        return {"action": "revised", "contradictions_resolved": len(actions), "details": actions}

    def _find_contradictions(self, subject, predicate, obj):
        opposite_map = {"is": "is-not", "is-not": "is", "has": "not-has", "not-has": "has"}
        opposite = opposite_map.get(predicate)
        if not opposite:
            return []
        rows = self.knowledge.conn.execute(
            "SELECT * FROM facts WHERE subject = ? AND predicate = ? AND object = ?",
            (subject, opposite, obj)
        ).fetchall()
        return [dict(r) for r in rows]

    def _lower_confidence(self, fact_id, factor=0.2):
        self.knowledge.conn.execute(
            "UPDATE facts SET confidence = confidence * ? WHERE id = ?",
            (factor, fact_id)
        )
        self.knowledge.conn.commit()

    def detect_and_resolve_all(self):
        """모든 모순 자동 해결."""
        contradictions = self.knowledge.find_contradictions()
        resolved = 0
        for c in contradictions:
            subject, obj = c["subject"], c["object"]
            f1 = self.knowledge.query_facts(subject=subject, predicate="is", obj=obj)
            f2 = self.knowledge.query_facts(subject=subject, predicate="is-not", obj=obj)
            if f1 and f2:
                c1, c2 = f1[0]["confidence"], f2[0]["confidence"]
                if c1 > c2:
                    self._lower_confidence(f2[0]["id"], 0.2)
                elif c2 > c1:
                    self._lower_confidence(f1[0]["id"], 0.2)
                else:
                    self._lower_confidence(f1[0]["id"], 0.5)
                    self._lower_confidence(f2[0]["id"], 0.5)
                resolved += 1
        return {"resolved": resolved, "total": len(contradictions)}

    def get_revision_history(self, limit=20):
        return self.revision_log[-limit:]

    def stats(self):
        return {"revisions": len(self.revision_log)}