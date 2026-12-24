"""Active experiment — 능동적 실험.

수정 사항:
- 실험 유형 확장: 유사성 검증, 관계 검증 추가
- 실험 결과를 learning_scheduler에 전달
"""
import time

from .hypothesis import HypothesisStore


class ActiveExperimenter:
    """능동적 실험 엔진."""

    def __init__(self, jarvis_ref):
        self.jarvis = jarvis_ref
        self.store = jarvis_ref.hypothesis_store
        self.knowledge = jarvis_ref.knowledge
        self.graph = jarvis_ref.graph
        self.causal = jarvis_ref.causal
        self.experiments = []

    # ============================================================
    # 실험 실행
    # ============================================================

    def run_experiment(self, max_experiments=3):
        candidates = self._find_experimentable_facts()
        results = []
        for cand in candidates[:max_experiments]:
            result = self._run_single_experiment(cand)
            if result:
                results.append(result)

        self.experiments.extend(results)

        # 실험 결과를 learning_scheduler에 전달
        try:
            for r in results:
                if r.get("outcome") == "confirmed":
                    self.jarvis.learning_scheduler._trigger(
                        "experiment_confirmed",
                        {
                            "type": r.get("type"),
                            "hypothesis_id": r.get("hypothesis_id"),
                        },
                    )
        except Exception:
            pass

        return {
            "experiments_run": len(results),
            "results": results,
            "timestamp": int(time.time()),
        }

    def _find_experimentable_facts(self):
        candidates = []

        rows = self.knowledge.conn.execute(
            "SELECT * FROM facts WHERE predicate = 'has' LIMIT 10"
        ).fetchall()
        for r in rows:
            candidates.append({
                "type": "property_generalization",
                "fact": dict(r),
            })

        rows = self.knowledge.conn.execute(
            "SELECT * FROM facts WHERE predicate = 'is' LIMIT 10"
        ).fetchall()
        for r in rows:
            candidates.append({
                "type": "inheritance",
                "fact": dict(r),
            })

        rows = self.knowledge.conn.execute(
            "SELECT * FROM facts WHERE predicate = 'causes' LIMIT 10"
        ).fetchall()
        for r in rows:
            candidates.append({
                "type": "causal_transfer",
                "fact": dict(r),
            })

        # 신규: 유사성 검증 (같은 부모를 공유하는 형제 쌍)
        try:
            rows = self.knowledge.conn.execute("""
                SELECT concept_b, COUNT(*) as c FROM relations
                WHERE relation = 'is-a'
                GROUP BY concept_b HAVING c >= 2 LIMIT 5
            """).fetchall()
            for r in rows:
                parent = r["concept_b"]
                children = self.graph.get_children(parent)
                if len(children) >= 2:
                    a = children[0][0]
                    b = children[1][0]
                    candidates.append({
                        "type": "similarity_verification",
                        "fact": {"a": a, "b": b, "parent": parent},
                    })
        except Exception:
            pass

        # 신규: 관계 검증 (같은 속성을 공유하는 개념 쌍)
        try:
            rows = self.knowledge.conn.execute("""
                SELECT object, COUNT(*) as c FROM facts
                WHERE predicate = 'has'
                GROUP BY object HAVING c >= 2 LIMIT 5
            """).fetchall()
            for r in rows:
                prop = r["object"]
                rows2 = self.knowledge.conn.execute(
                    """SELECT subject FROM facts
                       WHERE predicate = 'has' AND object = ? LIMIT 2""",
                    (prop,),
                ).fetchall()
                if len(rows2) >= 2:
                    candidates.append({
                        "type": "relation_verification",
                        "fact": {
                            "a": rows2[0]["subject"],
                            "b": rows2[1]["subject"],
                            "property": prop,
                        },
                    })
        except Exception:
            pass

        return candidates

    def _run_single_experiment(self, candidate):
        exp_type = candidate["type"]
        fact = candidate["fact"]

        if exp_type == "property_generalization":
            return self._experiment_property_generalization(fact)
        if exp_type == "inheritance":
            return self._experiment_inheritance(fact)
        if exp_type == "causal_transfer":
            return self._experiment_causal_transfer(fact)
        if exp_type == "similarity_verification":
            return self._experiment_similarity_verification(fact)
        if exp_type == "relation_verification":
            return self._experiment_relation_verification(fact)
        return None

    # ============================================================
    # 실험 1: 속성 일반화
    # ============================================================

    def _experiment_property_generalization(self, fact):
        subject = fact["subject"]
        prop = fact["object"]

        parents = self.graph.get_parents(subject)
        if not parents:
            return None

        siblings = set()
        for parent, _ in parents:
            for child, _ in self.graph.get_children(parent):
                if child != subject:
                    siblings.add(child)

        if not siblings:
            return None

        sibling = sorted(siblings)[0]

        hyp = self._register_expansion_hypothesis(
            kind="fact_hypothesis",
            content={
                "subject": sibling,
                "predicate": "has",
                "object": prop,
                "source": f"generalized from {subject}",
            },
        )

        existing = self.knowledge.query_facts(
            subject=sibling, predicate="has", obj=prop
        )
        not_has = self.knowledge.query_facts(
            subject=sibling, predicate="not-has", obj=prop
        )

        if existing:
            outcome = "confirmed"
            self.store.record_repair(
                hyp.id, "adjust", hyp.content, None,
                f"confirmed: {sibling} has {prop}",
            )
        elif not_has:
            outcome = "refuted"
            self.store.update_status(hyp.id, "retired")
            self.store.record_repair(
                hyp.id, "retire", hyp.content, None,
                f"refuted: {sibling} has not-has {prop}",
            )
        else:
            outcome = "unknown"
            self.store.update_status(hyp.id, "suspect")
            self.store.record_repair(
                hyp.id, "suspect", hyp.content, None,
                "unknown: need to verify",
            )

        return {
            "type": "property_generalization",
            "source_fact": {
                "subject": subject,
                "predicate": "has",
                "object": prop,
            },
            "target": sibling,
            "property": prop,
            "hypothesis_id": hyp.id,
            "outcome": outcome,
            "question": (
                f"'{sibling}'도 '{prop}'를 가지고 있어?"
                if outcome == "unknown" else None
            ),
        }

    # ============================================================
    # 실험 2: 상속
    # ============================================================

    def _experiment_inheritance(self, fact):
        subject = fact["subject"]
        parent = fact["object"]

        parent_facts = self.knowledge.query_facts(
            subject=parent, predicate="has"
        )
        if not parent_facts:
            return None

        prop = parent_facts[0]["object"]

        hyp = self._register_expansion_hypothesis(
            kind="fact_hypothesis",
            content={
                "subject": subject,
                "predicate": "has",
                "object": prop,
                "source": f"inherited from {parent}",
            },
        )

        existing = self.knowledge.query_facts(
            subject=subject, predicate="has", obj=prop
        )
        not_has = self.knowledge.query_facts(
            subject=subject, predicate="not-has", obj=prop
        )

        if existing:
            outcome = "confirmed"
            self.store.record_repair(
                hyp.id, "adjust", hyp.content, None,
                f"confirmed: {subject} has {prop}",
            )
        elif not_has:
            outcome = "refuted"
            self.store.update_status(hyp.id, "retired")
            self.store.record_repair(
                hyp.id, "retire", hyp.content, None,
                f"refuted: {subject} has not-has {prop}",
            )
        else:
            outcome = "unknown"
            self.store.update_status(hyp.id, "suspect")
            self.store.record_repair(
                hyp.id, "suspect", hyp.content, None,
                "unknown: need to verify",
            )

        return {
            "type": "inheritance",
            "source_fact": {
                "subject": subject,
                "predicate": "is",
                "object": parent,
            },
            "property": prop,
            "hypothesis_id": hyp.id,
            "outcome": outcome,
            "question": (
                f"'{subject}'도 '{prop}'를 가지고 있어?"
                if outcome == "unknown" else None
            ),
        }

    # ============================================================
    # 실험 3: 인과 전이
    # ============================================================

    def _experiment_causal_transfer(self, fact):
        cause = fact["subject"]
        effect = fact["object"]

        parents = self.graph.get_parents(cause)
        if not parents:
            return None

        siblings = set()
        for parent, _ in parents:
            for child, _ in self.graph.get_children(parent):
                if child != cause:
                    siblings.add(child)

        if not siblings:
            return None

        sibling = sorted(siblings)[0]

        hyp = self._register_expansion_hypothesis(
            kind="causal_hypothesis",
            content={
                "cause": sibling,
                "effect": effect,
                "source": f"generalized from {cause}",
            },
        )

        existing = self.causal.get_effects(sibling)
        has_effect = any(e["effect"] == effect for e in existing)

        if has_effect:
            outcome = "confirmed"
            self.store.record_repair(
                hyp.id, "adjust", hyp.content, None,
                f"confirmed: {sibling} causes {effect}",
            )
        else:
            outcome = "unknown"
            self.store.update_status(hyp.id, "suspect")
            self.store.record_repair(
                hyp.id, "suspect", hyp.content, None,
                "unknown: need to verify",
            )

        return {
            "type": "causal_transfer",
            "source_fact": {
                "subject": cause,
                "predicate": "causes",
                "object": effect,
            },
            "target": sibling,
            "effect": effect,
            "hypothesis_id": hyp.id,
            "outcome": outcome,
            "question": (
                f"'{sibling}'도 '{effect}'를 일으켜?"
                if outcome == "unknown" else None
            ),
        }

    # ============================================================
    # 실험 4: 유사성 검증 (신규)
    # ============================================================

    def _experiment_similarity_verification(self, fact):
        """같은 부모를 공유하는 형제 쌍의 유사성 검증."""
        a = fact["a"]
        b = fact["b"]
        parent = fact["parent"]

        hyp = self._register_expansion_hypothesis(
            kind="similarity",
            content={
                "a": a,
                "b": b,
                "reasons": [f"same_parent:{parent}"],
            },
        )

        # 실제로 유사한지 검증: 공통 속성 존재 여부
        facts_a = self.knowledge.query_facts(subject=a)
        facts_b = self.knowledge.query_facts(subject=b)
        objs_a = {f["object"] for f in facts_a}
        objs_b = {f["object"] for f in facts_b}
        common = objs_a & objs_b

        if common:
            outcome = "confirmed"
            self.store.record_repair(
                hyp.id, "adjust", hyp.content, None,
                f"confirmed: common properties {list(common)[:3]}",
            )
        else:
            outcome = "unknown"
            self.store.update_status(hyp.id, "suspect")
            self.store.record_repair(
                hyp.id, "suspect", hyp.content, None,
                "no common properties yet",
            )

        return {
            "type": "similarity_verification",
            "a": a,
            "b": b,
            "parent": parent,
            "common_properties": list(common)[:5],
            "hypothesis_id": hyp.id,
            "outcome": outcome,
            "question": (
                f"'{a}'와 '{b}'는 실제로 비슷해?"
                if outcome == "unknown" else None
            ),
        }

    # ============================================================
    # 실험 5: 관계 검증 (신규)
    # ============================================================

    def _experiment_relation_verification(self, fact):
        """같은 속성을 공유하는 개념 쌍의 관계 검증."""
        a = fact["a"]
        b = fact["b"]
        prop = fact["property"]

        hyp = self._register_expansion_hypothesis(
            kind="similarity",
            content={
                "a": a,
                "b": b,
                "reasons": [f"same_property:{prop}"],
            },
        )

        # 그래프에서 실제 연결 확인
        a_parents = {p for p, _ in self.graph.get_parents(a)}
        b_parents = {p for p, _ in self.graph.get_parents(b)}
        common_parents = a_parents & b_parents

        if common_parents:
            outcome = "confirmed"
            self.store.record_repair(
                hyp.id, "adjust", hyp.content, None,
                f"confirmed: common parents {list(common_parents)[:3]}",
            )
        else:
            outcome = "unknown"
            self.store.update_status(hyp.id, "suspect")
            self.store.record_repair(
                hyp.id, "suspect", hyp.content, None,
                "no common parents",
            )

        return {
            "type": "relation_verification",
            "a": a,
            "b": b,
            "property": prop,
            "common_parents": list(common_parents)[:3],
            "hypothesis_id": hyp.id,
            "outcome": outcome,
            "question": (
                f"'{a}'와 '{b}'는 관련이 있어?"
                if outcome == "unknown" else None
            ),
        }

    # ============================================================
    # 확장 가설 등록
    # ============================================================

    def _register_expansion_hypothesis(self, kind, content):
        if kind == "fact_hypothesis":
            existing = self.store.find_matching(
                kind=kind,
                predicate=lambda c, s=content["subject"],
                p=content["predicate"], o=content["object"]: (
                    c.get("subject") == s
                    and c.get("predicate") == p
                    and c.get("object") == o
                ),
                status=None,
            )
        elif kind == "causal_hypothesis":
            existing = self.store.find_matching(
                kind=kind,
                predicate=lambda c, ca=content["cause"],
                e=content["effect"]: (
                    c.get("cause") == ca and c.get("effect") == e
                ),
                status=None,
            )
        elif kind == "similarity":
            existing = self.store.find_matching(
                kind=kind,
                predicate=lambda c, a=content["a"], b=content["b"]: (
                    (c.get("a") == a and c.get("b") == b)
                    or (c.get("a") == b and c.get("b") == a)
                ),
                status=None,
            )
        else:
            existing = []

        if existing:
            return existing[0]

        return self.store.add_hypothesis(
            kind=kind,
            content=content,
            created_from={"source": "active_experiment"},
        )

    # ============================================================
    # 사용자 정정
    # ============================================================

    def correct(self, hypothesis_id, confirmed):
        hyp = self.store.get_hypothesis(hypothesis_id)
        if not hyp:
            return {"corrected": False}

        if confirmed:
            self.store.update_status(hyp.id, "active")
            self.store.record_repair(
                hyp.id, "adjust", hyp.content, None,
                "user confirmed experiment",
            )
            if hyp.kind == "fact_hypothesis":
                self.knowledge.add_fact(
                    hyp.content["subject"],
                    hyp.content["predicate"],
                    hyp.content["object"],
                    source="active_experiment_confirmed",
                    confidence=0.8,
                )
            elif hyp.kind == "causal_hypothesis":
                self.causal.add_causal(
                    hyp.content["cause"],
                    hyp.content["effect"],
                    strength=0.8,
                    source="active_experiment_confirmed",
                )
        else:
            self.store.update_status(hyp.id, "retired")
            self.store.record_repair(
                hyp.id, "retire", hyp.content, None,
                "user refuted experiment",
            )
        return {"corrected": True, "hypothesis_id": hypothesis_id}

    # ============================================================
    # 조회
    # ============================================================

    def get_pending_questions(self, limit=5):
        questions = []
        for exp in self.experiments:
            if exp.get("outcome") == "unknown" and exp.get("question"):
                questions.append({
                    "question": exp["question"],
                    "hypothesis_id": exp.get("hypothesis_id"),
                    "type": exp.get("type"),
                })
        return questions[-limit:]

    def stats(self):
        confirmed = sum(
            1 for e in self.experiments if e.get("outcome") == "confirmed"
        )
        refuted = sum(
            1 for e in self.experiments if e.get("outcome") == "refuted"
        )
        unknown = sum(
            1 for e in self.experiments if e.get("outcome") == "unknown"
        )
        return {
            "total_experiments": len(self.experiments),
            "confirmed": confirmed,
            "refuted": refuted,
            "unknown": unknown,
            "recent": self.experiments[-1] if self.experiments else None,
        }