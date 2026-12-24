"""Metaphor — 가설 기반 은유 이해.

기존(하드코딩): COMMON_METAPHORS 매핑
신규(가설): "A는 B의 은유다" 가설 → 예측 → 검증 → 수정

가설:
- kind="metaphor_mapping", content={"source": A, "target": B}
"""
from .hypothesis import (
    HypothesisStore, LearningLoop, Predictor, Verifier,
    DirectBlameAssigner, Repairer,
)


class MetaphorPredictor(Predictor):
    """가설 "A는 B의 은유다"를 입력에 적용."""

    def predict(self, hypothesis, input_data):
        source = input_data.get("source")
        if not source:
            return None
        if source != hypothesis.content.get("source"):
            return None
        return {
            "source": source,
            "target": hypothesis.content.get("target"),
            "applies": True,
        }


class MetaphorVerifier(Verifier):
    """예측 검증."""

    def verify(self, prediction, observation):
        obs_type = observation.get("type")
        if obs_type == "user_correction":
            return {
                "correct": bool(observation.get("valid", False)),
                "evidence": {"note": "user correction"},
            }
        if obs_type == "structural_check":
            return {
                "correct": bool(observation.get("valid", False)),
                "evidence": observation.get("evidence"),
            }
        return {"correct": True, "evidence": None}


class MetaphorRepairer(Repairer):
    """실패한 가설 수정."""

    def repair(self, culprit, failure_context):
        obs = failure_context.get("observation", {})
        obs_type = obs.get("type")
        actions = []
        if obs_type in ("user_correction", "structural_check"):
            if not obs.get("valid", False):
                actions.append({
                    "action": "retire",
                    "reason": "metaphor invalid",
                })
        return actions


class MetaphorEngine:
    """가설 기반 은유 엔진."""

    SEED_METAPHORS = {
        "시간": ["돈", "물", "화살", "강"],
        "인생": ["여행", "연극", "꿈"],
        "마음": ["바다", "정원", "불"],
        "지식": ["빛", "보물", "무기"],
        "사랑": ["불", "꽃", "전쟁"],
    }

    def __init__(self, knowledge, graph, analogy=None,
                 hypothesis_store=None, **kwargs):
        self.knowledge = knowledge
        self.graph = graph
        self.analogy = analogy
        self.store = hypothesis_store or HypothesisStore("hypotheses.db")
        self._owns_store = hypothesis_store is None
        self.loop = LearningLoop(
            self.store,
            MetaphorPredictor(),
            MetaphorVerifier(),
            DirectBlameAssigner(),
            MetaphorRepairer(),
        )
        self.learned_metaphors = []
        self._init_seed_hypotheses()

    def _init_seed_hypotheses(self):
        """씨앗 가설 초기화."""
        for source, targets in self.SEED_METAPHORS.items():
            for target in targets:
                existing = self.store.find_matching(
                    kind="metaphor_mapping",
                    predicate=lambda c, s=source, t=target: (
                        c.get("source") == s and c.get("target") == t
                    ),
                    status=None,
                )
                if existing:
                    continue
                self.store.add_hypothesis(
                    kind="metaphor_mapping",
                    content={"source": source, "target": target},
                    created_from={"source": "seed_hypothesis"},
                )

    def understand(self, source, target):
        """은유 이해: 'source는 target이다'."""
        target_facts = self.knowledge.query_facts(subject=target)
        if not target_facts:
            return None

        mappings = []
        for f in target_facts:
            if f["predicate"] == "has":
                mappings.append({
                    "property": f["object"],
                    "source": target,
                    "target": source,
                    "confidence": 0.5,
                })

        if not mappings:
            return None

        result = {
            "metaphor": f"{source}은 {target}이다",
            "mappings": mappings,
            "interpretation": self._interpret(source, target, mappings),
        }
        self.learned_metaphors.append(result)
        return result

    def _interpret(self, source, target, mappings):
        if not mappings:
            return f"{source}을 {target}처럼 이해할 수 있다"
        props = [m["property"] for m in mappings[:3]]
        return (
            f"{source}은 {target}처럼 "
            f"{', '.join(props)}의 속성을 가진다"
        )

    def generate_metaphor(self, concept):
        """개념에 대한 은유 생성 (가설 기반)."""
        hyps = self.store.find_matching(
            kind="metaphor_mapping",
            predicate=lambda c, s=concept: c.get("source") == s,
            status="active",
        )
        results = [
            f"{concept}은 {h.content['target']}이다" for h in hyps
        ]
        if results:
            return results

        if self.analogy:
            similar = self.analogy.find_similar_concepts(concept, limit=3)
            return [
                f"{concept}은 {s['concept']}와 비슷하다"
                for s in similar
            ]
        return []

    def is_metaphor(self, text):
        """은유 표현인지 판단 (구조적)."""
        if "는 " in text and "이다" in text:
            parts = text.split("는 ")
            if len(parts) == 2 and "이다" in parts[1]:
                return True
        return False

    def learn_metaphor(self, source, target):
        """새 은유 학습."""
        existing = self.store.find_matching(
            kind="metaphor_mapping",
            predicate=lambda c, s=source, t=target: (
                c.get("source") == s and c.get("target") == t
            ),
            status=None,
        )
        if existing:
            return {"learned": False, "reason": "이미 존재"}
        hyp = self.store.add_hypothesis(
            kind="metaphor_mapping",
            content={"source": source, "target": target},
            created_from={"source": "learning"},
        )
        return {"learned": True, "hypothesis_id": hyp.id}

    def correct(self, source, target, valid):
        """사용자 정정: 이 은유는 유효하다/아니다."""
        hyps = self.store.find_matching(
            kind="metaphor_mapping",
            predicate=lambda c, s=source, t=target: (
                c.get("source") == s and c.get("target") == t
            ),
            status="active",
        )
        if not hyps:
            if valid:
                self.store.add_hypothesis(
                    kind="metaphor_mapping",
                    content={"source": source, "target": target},
                    created_from={"source": "user_correction"},
                )
            return {"corrected": True}
        records = self.loop.predict(hyps, {"source": source})
        self.loop.observe(
            records,
            {"type": "user_correction", "valid": valid},
            source="user_correction",
        )
        return {"corrected": True}

    def stats(self):
        hyps = self.store.find_hypotheses(kind="metaphor_mapping")
        return {
            "learned_metaphors": len(self.learned_metaphors),
            "total_hypotheses": len(hyps),
            "active": sum(1 for h in hyps if h.status == "active"),
            "suspect": sum(1 for h in hyps if h.status == "suspect"),
            "retired": sum(1 for h in hyps if h.status == "retired"),
        }

    def close(self):
        if self._owns_store:
            self.store.close()