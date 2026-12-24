"""Transfer learning — 가설 기반 도메인 간 지식 전이.

기존(통계): 공통 속성 수 / Jaccard 유사도
신규(가설): "A의 속성 P는 B에도 적용된다" 가설 → 예측 → 검증 → 수정

가설:
- kind="property_transfer",
  content={"source": A, "target": B, "property": P}

검증:
- target이 이미 P를 가지고 있는가 → 확인
- target이 P를 not-has 하는가 → 반증
- 사용자 정정
"""
import time

from .hypothesis import (
    HypothesisStore, LearningLoop, Predictor, Verifier,
    DirectBlameAssigner, Repairer,
)


class TransferPredictor(Predictor):
    """가설 "A의 속성 P는 B에도 적용된다"를 입력에 적용."""

    def predict(self, hypothesis, input_data):
        source = input_data.get("source")
        target = input_data.get("target")
        if source != hypothesis.content.get("source"):
            return None
        if target != hypothesis.content.get("target"):
            return None
        return {
            "source": source,
            "target": target,
            "property": hypothesis.content.get("property"),
            "will_hold": True,
        }


class TransferVerifier(Verifier):
    """예측 검증."""

    def verify(self, prediction, observation):
        obs_type = observation.get("type")
        if obs_type == "fact_check":
            return {
                "correct": bool(observation.get("holds", False)),
                "evidence": {"note": observation.get("note", "")},
            }
        if obs_type == "user_correction":
            return {
                "correct": bool(observation.get("correct", False)),
                "evidence": {"note": "user correction"},
            }
        return {"correct": True, "evidence": None}


class TransferRepairer(Repairer):
    """실패한 가설 수정."""

    def repair(self, culprit, failure_context):
        obs = failure_context.get("observation", {})
        obs_type = obs.get("type")
        actions = []

        if obs_type == "fact_check" and not obs.get("holds", False):
            actions.append({
                "action": "retire",
                "reason": "target does not have property (or has not-has)",
            })
        elif obs_type == "user_correction" and not obs.get("correct", False):
            actions.append({
                "action": "retire",
                "reason": "user correction: transfer invalid",
            })

        return actions


class TransferLearner:
    """가설 기반 전이 학습."""

    def __init__(self, knowledge, graph, analogy=None, causal=None,
                 hypothesis_store=None, **kwargs):
        self.knowledge = knowledge
        self.graph = graph
        self.analogy = analogy
        self.causal = causal
        self.store = hypothesis_store or HypothesisStore("hypotheses.db")
        self._owns_store = hypothesis_store is None
        self.loop = LearningLoop(
            self.store,
            TransferPredictor(),
            TransferVerifier(),
            DirectBlameAssigner(),
            TransferRepairer(),
        )
        self.transfers = []

    # ============================================================
    # 1. 전이 가능한 지식 찾기 (구조적)
    # ============================================================

    def _get_domain_concepts(self, domain):
        descendants = [c for c, _ in self.graph.get_descendants(domain)]
        if domain not in descendants:
            descendants.append(domain)
        return descendants[:20]

    def find_transferable(self, source_domain, target_domain):
        """전이 가능한 지식 찾기.

        구조적: source와 target이 같은 부모를 공유하면 후보.
        """
        source_concepts = self._get_domain_concepts(source_domain)
        target_concepts = self._get_domain_concepts(target_domain)

        if not source_concepts or not target_concepts:
            return []

        transferable = []
        for sc in source_concepts:
            sc_facts = self.knowledge.query_facts(subject=sc)
            if not sc_facts:
                continue
            sc_props = {f["object"] for f in sc_facts if f["predicate"] == "has"}
            if not sc_props:
                continue

            sc_parents = {c for c, _ in self.graph.get_parents(sc)}
            if not sc_parents:
                continue

            for tc in target_concepts:
                if tc == sc:
                    continue
                tc_parents = {c for c, _ in self.graph.get_parents(tc)}
                common_parents = sc_parents & tc_parents
                if not common_parents:
                    continue

                tc_facts = self.knowledge.query_facts(subject=tc)
                tc_props = {
                    f["object"] for f in tc_facts if f["predicate"] == "has"
                }
                tc_not_has = {
                    f["object"] for f in tc_facts
                    if f["predicate"] == "not-has"
                }

                # target이 아직 가지고 있지 않고, not-has도 아닌 속성
                candidates = sc_props - tc_props - tc_not_has
                if not candidates:
                    continue

                transferable.append({
                    "source": sc,
                    "target": tc,
                    "common_parents": list(common_parents),
                    "transferable_properties": list(candidates),
                })

        return transferable[:10]

    # ============================================================
    # 2. 실제 전이 (가설 등록 + 검증)
    # ============================================================

    def transfer(self, source_concept, target_concept, min_confidence=0.5):
        """source의 속성을 target에 전이.

        min_confidence 인자는 호환성용. 통계로는 쓰지 않음.
        """
        source_facts = self.knowledge.query_facts(subject=source_concept)
        if not source_facts:
            return {"transferred": 0}

        source_parents = {c for c, _ in self.graph.get_parents(source_concept)}
        target_parents = {c for c, _ in self.graph.get_parents(target_concept)}
        common_parents = source_parents & target_parents
        if not common_parents:
            return {"transferred": 0, "reason": "공통 부모 없음"}

        transferred = []
        for f in source_facts:
            if f["predicate"] != "has":
                continue
            prop = f["object"]

            # target이 이미 가지고 있으면 skip
            existing_has = self.knowledge.query_facts(
                subject=target_concept, predicate="has", obj=prop
            )
            if existing_has:
                continue

            # target이 not-has면 반증 → 가설 등록 후 retire
            existing_not_has = self.knowledge.query_facts(
                subject=target_concept, predicate="not-has", obj=prop
            )

            # 가설 등록
            hyps = self.store.find_matching(
                kind="property_transfer",
                predicate=lambda x, s=source_concept, t=target_concept, p=prop: (
                    x.get("source") == s and x.get("target") == t
                    and x.get("property") == p
                ),
                status=None,
            )
            if hyps:
                hyp = hyps[0]
            else:
                hyp = self.store.add_hypothesis(
                    kind="property_transfer",
                    content={
                        "source": source_concept,
                        "target": target_concept,
                        "property": prop,
                        "common_parents": list(common_parents),
                    },
                    created_from={"source": "structural_similarity"},
                )

            # 검증: target이 not-has면 반증
            if existing_not_has:
                records = self.loop.predict(
                    [hyp], {"source": source_concept, "target": target_concept}
                )
                self.loop.observe(
                    records,
                    {
                        "type": "fact_check",
                        "holds": False,
                        "note": "target has not-has",
                    },
                    source="self_consistency",
                )
                continue

            # target에 속성 추가 (가설 검증 전 잠정적)
            self.knowledge.add_fact(
                target_concept, "has", prop,
                source="transfer_learning",
                confidence=0.5,
            )
            transferred.append({
                "property": prop,
                "hypothesis_id": hyp.id,
            })

        result = {
            "source": source_concept,
            "target": target_concept,
            "common_parents": list(common_parents)[:3],
            "transferred": len(transferred),
            "details": transferred,
            "timestamp": int(time.time()),
        }
        self.transfers.append(result)
        return result

    def transfer_domain(self, source_domain, target_domain):
        """도메인 전체 전이."""
        candidates = self.find_transferable(source_domain, target_domain)
        results = []
        for c in candidates[:5]:
            r = self.transfer(c["source"], c["target"])
            if r["transferred"] > 0:
                results.append(r)
        return {
            "source_domain": source_domain,
            "target_domain": target_domain,
            "total_transfers": len(results),
            "details": results,
        }

    # ============================================================
    # 3. 사용자 정정
    # ============================================================

    def correct(self, source_concept, target_concept, property_name, correct):
        """사용자 정정: A의 속성 P가 B에 적용되는가."""
        hyps = self.store.find_matching(
            kind="property_transfer",
            predicate=lambda x, s=source_concept, t=target_concept, p=property_name: (
                x.get("source") == s and x.get("target") == t
                and x.get("property") == p
            ),
            status="active",
        )
        if not hyps:
            return {"corrected": False}
        records = self.loop.predict(
            hyps, {"source": source_concept, "target": target_concept}
        )
        self.loop.observe(
            records,
            {"type": "user_correction", "correct": correct},
            source="user_correction",
        )
        return {"corrected": True}

    def stats(self):
        hyps = self.store.find_hypotheses(kind="property_transfer")
        return {
            "total_transfers": len(self.transfers),
            "total_hypotheses": len(hyps),
            "active": sum(1 for h in hyps if h.status == "active"),
            "suspect": sum(1 for h in hyps if h.status == "suspect"),
            "retired": sum(1 for h in hyps if h.status == "retired"),
            "recent": self.transfers[-1] if self.transfers else None,
        }

    def close(self):
        if self._owns_store:
            self.store.close()