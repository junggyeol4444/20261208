"""Analogy — 가설 기반 유추 추론.

기존(통계): 공통 조상 수 / Jaccard 유사도
신규(가설): "A:B :: C:D" 가설 → 예측 → 검증 → 수정

가설:
- kind="analogy", content={"a": A, "b": B, "c": C, "d": D, "relation": R}
- kind="similarity", content={"a": A, "b": B, "reason": "structural"}

구조적 유사성:
- 통계적 공통 조상 수 아님.
- 같은 부모를 가지는가, 같은 속성을 가지는가, 같은 관계 패턴을 가지는가.
"""
from .hypothesis import (
    HypothesisStore, LearningLoop, Predictor, Verifier,
    DirectBlameAssigner, Repairer,
)


class AnalogyPredictor(Predictor):
    """가설 "A:B :: C:D"를 입력에 적용."""

    def predict(self, hypothesis, input_data):
        a = input_data.get("a")
        b = input_data.get("b")
        if not a or not b:
            return None
        if a != hypothesis.content.get("a") or b != hypothesis.content.get("b"):
            return None
        return {
            "a": a,
            "b": b,
            "c": hypothesis.content.get("c"),
            "d": hypothesis.content.get("d"),
            "relation": hypothesis.content.get("relation"),
            "applies": True,
        }


class AnalogyVerifier(Verifier):
    """예측 검증."""

    def verify(self, prediction, observation):
        obs_type = observation.get("type")
        if obs_type == "relation_check":
            return {
                "correct": bool(observation.get("exists", False)),
                "evidence": {"note": "C:D relation check"},
            }
        if obs_type == "user_correction":
            return {
                "correct": bool(observation.get("correct", False)),
                "evidence": {"note": "user correction"},
            }
        return {"correct": True, "evidence": None}


class AnalogyRepairer(Repairer):
    """실패한 가설 수정."""

    def repair(self, culprit, failure_context):
        obs = failure_context.get("observation", {})
        obs_type = obs.get("type")
        actions = []

        if obs_type == "relation_check" and not obs.get("exists", False):
            actions.append({
                "action": "retire",
                "reason": "C:D relation does not exist",
            })
        elif obs_type == "user_correction" and not obs.get("correct", False):
            actions.append({
                "action": "retire",
                "reason": "user correction: analogy invalid",
            })

        return actions


class AnalogyEngine:
    """가설 기반 유추 엔진."""

    def __init__(self, knowledge, graph, hypothesis_store=None, **kwargs):
        self.knowledge = knowledge
        self.graph = graph
        self.store = hypothesis_store or HypothesisStore("hypotheses.db")
        self._owns_store = hypothesis_store is None
        self.loop = LearningLoop(
            self.store,
            AnalogyPredictor(),
            AnalogyVerifier(),
            DirectBlameAssigner(),
            AnalogyRepairer(),
        )

    # ============================================================
    # 1. 유추 찾기 (구조적)
    # ============================================================

    def _find_relation(self, a, b):
        """A:B의 관계 찾기."""
        facts = self.knowledge.query_facts(subject=a, obj=b)
        if facts:
            return [f["predicate"] for f in facts]
        facts = self.knowledge.query_facts(subject=a)
        for f in facts:
            if f["predicate"] == b:
                return [f["predicate"]]
        return []

    def find_analogies(self, a, b, limit=5):
        """A:B 관계와 유사한 C:D 찾기.

        구조적: A:B의 관계 R을 찾고, 같은 R을 가진 다른 쌍 C:D를 찾음.
        """
        relations = self._find_relation(a, b)
        if not relations:
            return []

        analogies = []
        for rel in relations:
            rows = self.knowledge.conn.execute(
                """SELECT subject, object FROM facts
                   WHERE predicate = ? AND subject != ? AND object != ?""",
                (rel, a, b),
            ).fetchall()
            for r in rows:
                c, d = r["subject"], r["object"]
                hyp = self._register_analogy_hypothesis(a, b, c, d, rel)
                # 검증: C:D 관계가 실제로 존재하는가?
                records = self.loop.predict([hyp], {"a": a, "b": b})
                self.loop.observe(
                    records,
                    {"type": "relation_check", "exists": True},
                    source="self_consistency",
                )
                analogies.append({
                    "source": f"{a}:{b}",
                    "target": f"{c}:{d}",
                    "relation": rel,
                    "hypothesis_id": hyp.id,
                })
        return analogies[:limit]

    def _register_analogy_hypothesis(self, a, b, c, d, relation):
        existing = self.store.find_matching(
            kind="analogy",
            predicate=lambda x, a=a, b=b, c=c, d=d: (
                x.get("a") == a and x.get("b") == b
                and x.get("c") == c and x.get("d") == d
            ),
            status=None,
        )
        if existing:
            return existing[0]
        return self.store.add_hypothesis(
            kind="analogy",
            content={
                "a": a, "b": b, "c": c, "d": d,
                "relation": relation,
            },
            created_from={"source": "structural_relation_match"},
        )

    # ============================================================
    # 2. 속성 전이 (구조적)
    # ============================================================

    def transfer_property(self, source_concept, target_concept, property_name):
        """유추를 통한 속성 전이.

        구조적: source와 target이 같은 부모를 가지면 후보.
        """
        source_has = self.knowledge.query_facts(
            subject=source_concept, predicate="has", obj=property_name
        )
        if not source_has:
            return None

        # 구조적 조건: 같은 부모 공유
        source_parents = {c for c, _ in self.graph.get_parents(source_concept)}
        target_parents = {c for c, _ in self.graph.get_parents(target_concept)}
        common_parents = source_parents & target_parents
        if not common_parents:
            return None

        # 가설 등록
        existing = self.store.find_matching(
            kind="property_transfer",
            predicate=lambda x, s=source_concept, t=target_concept, p=property_name: (
                x.get("source") == s and x.get("target") == t
                and x.get("property") == p
            ),
            status=None,
        )
        if existing:
            hyp = existing[0]
        else:
            hyp = self.store.add_hypothesis(
                kind="property_transfer",
                content={
                    "source": source_concept,
                    "target": target_concept,
                    "property": property_name,
                    "common_parents": list(common_parents),
                },
                created_from={"source": "structural_similarity"},
            )

        return {
            "transfer": True,
            "property": property_name,
            "from": source_concept,
            "to": target_concept,
            "common_parents": list(common_parents),
            "hypothesis_id": hyp.id,
        }

    # ============================================================
    # 3. 유사 개념 찾기 (구조적)
    # ============================================================

    def find_similar_concepts(self, concept, limit=5):
        """구조적으로 유사한 개념 찾기.

        통계적 유사도(공통 조상 수) 아님.
        구조적: 같은 부모를 가지거나, 같은 속성을 가지거나, 같은 관계 패턴.
        """
        candidates = {}

        # 1. 같은 부모를 가진 형제
        parents = self.graph.get_parents(concept)
        for parent, _ in parents:
            for child, _ in self.graph.get_children(parent):
                if child != concept:
                    candidates.setdefault(child, set()).add(
                        f"same_parent:{parent}"
                    )

        # 2. 같은 속성을 가진 개념
        facts = self.knowledge.query_facts(subject=concept)
        props = {f["object"] for f in facts if f["predicate"] == "has"}
        for prop in props:
            rows = self.knowledge.conn.execute(
                """SELECT DISTINCT subject FROM facts
                   WHERE predicate = 'has' AND object = ? AND subject != ?""",
                (prop, concept),
            ).fetchall()
            for r in rows:
                candidates.setdefault(r["subject"], set()).add(
                    f"same_property:{prop}"
                )

        result = []
        for c, reasons in candidates.items():
            # 가설 등록
            existing = self.store.find_matching(
                kind="similarity",
                predicate=lambda x, a=concept, b=c: (
                    (x.get("a") == a and x.get("b") == b)
                    or (x.get("a") == b and x.get("b") == a)
                ),
                status=None,
            )
            if existing:
                hyp = existing[0]
            else:
                hyp = self.store.add_hypothesis(
                    kind="similarity",
                    content={
                        "a": concept,
                        "b": c,
                        "reasons": sorted(reasons),
                    },
                    created_from={"source": "structural_similarity"},
                )
            result.append({
                "concept": c,
                "reasons": sorted(reasons),
                "hypothesis_id": hyp.id,
            })

        result.sort(key=lambda x: -len(x["reasons"]))
        return result[:limit]

    # ============================================================
    # 4. 사용자 정정
    # ============================================================

    def correct_analogy(self, a, b, c, d, correct):
        """사용자 정정: A:B :: C:D가 맞다/아니다."""
        hyps = self.store.find_matching(
            kind="analogy",
            predicate=lambda x, a=a, b=b, c=c, d=d: (
                x.get("a") == a and x.get("b") == b
                and x.get("c") == c and x.get("d") == d
            ),
            status="active",
        )
        if not hyps:
            return {"corrected": False}
        records = self.loop.predict(hyps, {"a": a, "b": b})
        self.loop.observe(
            records,
            {"type": "user_correction", "correct": correct},
            source="user_correction",
        )
        return {"corrected": True}

    def correct_similarity(self, a, b, correct):
        """사용자 정정: A와 B는 유사하다/아니다."""
        hyps = self.store.find_matching(
            kind="similarity",
            predicate=lambda x, a=a, b=b: (
                (x.get("a") == a and x.get("b") == b)
                or (x.get("a") == b and x.get("b") == a)
            ),
            status="active",
        )
        if not hyps:
            return {"corrected": False}
        for h in hyps:
            if correct:
                # 이미 활성이면 유지
                continue
            else:
                self.store.update_status(h.id, "retired")
                self.store.record_repair(
                    h.id, "retire", h.content, None,
                    "user correction: not similar",
                )
        return {"corrected": True}

    def stats(self):
        analogies = self.store.find_hypotheses(kind="analogy")
        similarities = self.store.find_hypotheses(kind="similarity")
        transfers = self.store.find_hypotheses(kind="property_transfer")
        return {
            "total_analogies": len(analogies),
            "active_analogies": sum(1 for h in analogies if h.status == "active"),
            "total_similarities": len(similarities),
            "active_similarities": sum(1 for h in similarities if h.status == "active"),
            "total_transfers": len(transfers),
            "active_transfers": sum(1 for h in transfers if h.status == "active"),
        }

    def close(self):
        if self._owns_store:
            self.store.close()