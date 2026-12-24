"""Concept former — 가설 기반 개념 형성.

기존(통계): 등장 횟수 ≥ 3 → 개념 승격
신규(가설): "W는 개념이다" 가설 → 예측 → 검증 → 수정

가설 생성:
- 구조적 관찰: facts/relations에 등장하지만 concepts에 없는 단어
- 사용자 정정: "W는 개념이야"

검증:
- W 관련 사실이 모순 없이 존재하는가
- 사용자가 W를 개념으로 확인했는가
"""
import time
from collections import defaultdict

from .hypothesis import (
    HypothesisStore, LearningLoop, Predictor, Verifier,
    DirectBlameAssigner, Repairer,
)


class ConceptPredictor(Predictor):
    """가설 "W는 개념"을 입력에 적용."""

    def predict(self, hypothesis, input_data):
        word = input_data.get("word")
        if not word:
            return None
        hyp_word = hypothesis.content.get("word")
        if hyp_word != word:
            return None
        return {
            "word": word,
            "is_concept": True,
            "kind": hypothesis.content.get("kind", "entity"),
        }


class ConceptVerifier(Verifier):
    """예측 검증."""

    def verify(self, prediction, observation):
        obs_type = observation.get("type")
        if obs_type == "user_confirmation":
            return {
                "correct": bool(observation.get("is_concept", False)),
                "evidence": {"note": "user confirmation"},
            }
        if obs_type == "user_rejection":
            return {
                "correct": False,
                "evidence": {"note": "user rejected"},
            }
        if obs_type == "fact_consistency":
            return {
                "correct": bool(observation.get("consistent", True)),
                "evidence": observation.get("evidence"),
            }
        return {"correct": True, "evidence": None}


class ConceptRepairer(Repairer):
    """실패한 가설 수정."""

    def repair(self, culprit, failure_context):
        obs = failure_context.get("observation", {})
        obs_type = obs.get("type")
        actions = []

        if obs_type == "user_rejection":
            actions.append({
                "action": "retire",
                "reason": "user rejected concept",
            })
        elif obs_type == "user_confirmation":
            if not obs.get("is_concept", False):
                actions.append({
                    "action": "retire",
                    "reason": "user says not a concept",
                })
        elif obs_type == "fact_consistency":
            if not obs.get("consistent", True):
                actions.append({
                    "action": "suspect",
                    "reason": "facts about this concept are inconsistent",
                })

        return actions


class ConceptFormer:
    """가설 기반 개념 형성기."""

    def __init__(self, knowledge, graph, hypothesis_store=None, **kwargs):
        self.knowledge = knowledge
        self.graph = graph
        self.store = hypothesis_store or HypothesisStore("hypotheses.db")
        self._owns_store = hypothesis_store is None
        self.loop = LearningLoop(
            self.store,
            ConceptPredictor(),
            ConceptVerifier(),
            DirectBlameAssigner(),
            ConceptRepairer(),
        )
        self.formed_concepts = []

    def find_candidate_concepts(self, min_occurrences=3):
        """후보 개념 찾기.

        min_occurrences 인자는 호환성용. 통계로는 쓰지 않음.
        구조적 관찰: facts에 등장하지만 concepts에 없는 단어.
        """
        candidates = set()
        rows = self.knowledge.conn.execute(
            "SELECT DISTINCT subject FROM facts"
        ).fetchall()
        for r in rows:
            candidates.add(r["subject"])
        rows = self.knowledge.conn.execute(
            "SELECT DISTINCT object FROM facts"
        ).fetchall()
        for r in rows:
            candidates.add(r["object"])

        existing = set()
        for r in self.knowledge.conn.execute(
            "SELECT name FROM concepts"
        ).fetchall():
            existing.add(r["name"])

        result = []
        for word in candidates:
            if word in existing:
                continue
            if len(word) < 2:
                continue
            result.append({"name": word})
        return result

    def infer_kind(self, concept_name):
        """부모의 kind 상속."""
        parents = self.graph.get_parents(concept_name)
        if parents:
            for parent, _ in parents[:3]:
                pc = self.knowledge.get_concept(parent)
                if pc and pc.get("kind"):
                    return pc["kind"]
        return "entity"

    def form_concept(self, concept_name, kind=None, description=None):
        """개념 형성. 가설로 등록하고 실제 concepts 테이블에 추가."""
        if kind is None:
            kind = self.infer_kind(concept_name)

        existing = self.store.find_matching(
            kind="concept",
            predicate=lambda c, w=concept_name: c.get("word") == w,
            status=None,
        )
        if existing:
            hyp = existing[0]
        else:
            hyp = self.store.add_hypothesis(
                kind="concept",
                content={"word": concept_name, "kind": kind},
                created_from={"source": "structural_observation"},
            )

        self.knowledge.add_concept(
            concept_name, kind=kind, description=description
        )

        record = {
            "name": concept_name,
            "kind": kind,
            "hypothesis_id": hyp.id,
            "timestamp": int(time.time()),
        }
        self.formed_concepts.append(record)
        return record

    def form_all(self, min_occurrences=3, limit=20):
        """후보 중 limit개까지 개념 형성."""
        candidates = self.find_candidate_concepts(
            min_occurrences=min_occurrences
        )
        formed = [
            self.form_concept(c["name"]) for c in candidates[:limit]
        ]
        return {
            "formed": len(formed),
            "candidates": len(candidates),
            "details": formed,
        }

    def verify_concept(self, concept_name):
        """개념 가설 검증: 관련 사실이 모순 없이 존재하는가."""
        hyps = self.store.find_matching(
            kind="concept",
            predicate=lambda c, w=concept_name: c.get("word") == w,
            status="active",
        )
        if not hyps:
            return {"verified": False}

        contradictions = self.knowledge.find_contradictions()
        related = [
            c for c in contradictions
            if c.get("subject") == concept_name
        ]
        records = self.loop.predict(hyps, {"word": concept_name})
        self.loop.observe(
            records,
            {
                "type": "fact_consistency",
                "consistent": len(related) == 0,
                "evidence": {"contradiction_count": len(related)},
            },
            source="self_consistency",
        )
        return {"verified": True, "contradictions": len(related)}

    def correct(self, concept_name, is_concept=True, kind=None):
        """사용자 정정: W는 개념이다/아니다."""
        hyps = self.store.find_matching(
            kind="concept",
            predicate=lambda c, w=concept_name: c.get("word") == w,
            status="active",
        )
        if is_concept:
            if hyps:
                records = self.loop.predict(hyps, {"word": concept_name})
                self.loop.observe(
                    records,
                    {"type": "user_confirmation", "is_concept": True},
                    source="user_correction",
                )
            else:
                self.store.add_hypothesis(
                    kind="concept",
                    content={
                        "word": concept_name,
                        "kind": kind or "entity",
                    },
                    created_from={"source": "user_correction"},
                )
            self.knowledge.add_concept(
                concept_name, kind=kind or "entity"
            )
        else:
            if hyps:
                records = self.loop.predict(hyps, {"word": concept_name})
                self.loop.observe(
                    records,
                    {"type": "user_rejection"},
                    source="user_correction",
                )
        return {
            "corrected": True,
            "word": concept_name,
            "is_concept": is_concept,
        }

    def cluster_related(self, concept_name, min_common=2):
        """형제 개념 클러스터링 (구조적)."""
        parents = {p for p, _ in self.graph.get_parents(concept_name)}
        if not parents:
            return []
        siblings = defaultdict(int)
        for parent in parents:
            for child, _ in self.graph.get_children(parent):
                if child != concept_name:
                    siblings[child] += 1
        cluster = [
            {"concept": c, "common_parents": n}
            for c, n in siblings.items() if n >= min_common
        ]
        cluster.sort(key=lambda x: -x["common_parents"])
        return cluster

    def stats(self):
        hyps = self.store.find_hypotheses(kind="concept")
        return {
            "total_hypotheses": len(hyps),
            "active": sum(1 for h in hyps if h.status == "active"),
            "suspect": sum(1 for h in hyps if h.status == "suspect"),
            "retired": sum(1 for h in hyps if h.status == "retired"),
            "formed_total": len(self.formed_concepts),
            "recent": self.formed_concepts[-5:],
        }

    def close(self):
        if self._owns_store:
            self.store.close()