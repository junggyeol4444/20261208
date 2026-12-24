"""World model — 가설 기반 물리적 상식 + 공간/시간 관계.

기존(하드코딩): PHYSICAL_COMMONSENSE, SPATIAL_RELATIONS, TEMPORAL_RELATIONS
신규(가설): "개념 C는 속성 P를 가진다" / "A는 B의 위에 있다" 가설

가설:
- kind="physical_property", content={"concept": C, "property": P}
- kind="physical_cause", content={"concept": C, "effect": E}
- kind="spatial_relation", content={"a": A, "relation": R, "b": B}
- kind="temporal_relation", content={"a": A, "relation": R, "b": B}
"""
import time

from .hypothesis import (
    HypothesisStore, LearningLoop, Predictor, Verifier,
    DirectBlameAssigner, Repairer,
)


class PhysicalPredictor(Predictor):
    """가설 "개념 C는 속성 P를 가진다"를 입력에 적용."""

    def predict(self, hypothesis, input_data):
        concept = input_data.get("concept")
        if not concept:
            return None
        if concept != hypothesis.content.get("concept"):
            return None
        return {
            "concept": concept,
            "property": hypothesis.content.get("property"),
            "applies": True,
        }


class PhysicalVerifier(Verifier):
    """예측 검증."""

    def verify(self, prediction, observation):
        obs_type = observation.get("type")
        if obs_type == "user_correction":
            return {
                "correct": bool(observation.get("holds", False)),
                "evidence": {"note": "user correction"},
            }
        if obs_type == "fact_check":
            return {
                "correct": bool(observation.get("holds", False)),
                "evidence": observation.get("evidence"),
            }
        return {"correct": True, "evidence": None}


class PhysicalRepairer(Repairer):
    """실패한 가설 수정."""

    def repair(self, culprit, failure_context):
        obs = failure_context.get("observation", {})
        obs_type = obs.get("type")
        actions = []
        if obs_type in ("user_correction", "fact_check"):
            if not obs.get("holds", False):
                actions.append({
                    "action": "retire",
                    "reason": "property does not hold",
                })
        return actions


class WorldModel:
    """가설 기반 세계 모델."""

    # 씨앗 가설 (사용자 정정으로 수정 가능)
    SEED_PHYSICAL = {
        "중력": {
            "properties": ["아래로"],
            "causes": ["낙하", "무게"],
        },
        "물": {
            "properties": ["액체", "흐름", "투명"],
            "causes": ["젖음"],
        },
        "불": {
            "properties": ["뜨거움", "빛"],
            "causes": ["연소", "화상"],
        },
        "얼음": {
            "properties": ["차가움", "고체"],
            "causes": ["녹음"],
        },
        "공기": {
            "properties": ["투명", "가벼움"],
            "causes": ["호흡"],
        },
        "생명": {
            "properties": ["성장", "번식", "죽음"],
            "causes": [],
        },
        "시간": {
            "properties": ["흐름", "되돌릴 수 없음"],
            "causes": [],
        },
        "공간": {
            "properties": ["3차원", "확장"],
            "causes": [],
        },
    }

    SEED_SPATIAL = {
        "위": "above",
        "아래": "below",
        "왼쪽": "left",
        "오른쪽": "right",
        "앞": "front",
        "뒤": "back",
        "안": "inside",
        "밖": "outside",
        "가까이": "near",
        "멀리": "far",
    }

    SEED_TEMPORAL = {
        "전": "before",
        "후": "after",
        "동안": "during",
        "지금": "now",
        "과거": "past",
        "미래": "future",
    }

    def __init__(self, knowledge, graph, hypothesis_store=None, **kwargs):
        self.knowledge = knowledge
        self.graph = graph
        self.store = hypothesis_store or HypothesisStore("hypotheses.db")
        self._owns_store = hypothesis_store is None
        self.loop = LearningLoop(
            self.store,
            PhysicalPredictor(),
            PhysicalVerifier(),
            DirectBlameAssigner(),
            PhysicalRepairer(),
        )
        self.learned_facts = []
        self._init_seed_hypotheses()

    def _init_seed_hypotheses(self):
        """씨앗 가설 초기화."""
        for concept, data in self.SEED_PHYSICAL.items():
            for prop in data.get("properties", []):
                existing = self.store.find_matching(
                    kind="physical_property",
                    predicate=lambda c, cn=concept, p=prop: (
                        c.get("concept") == cn and c.get("property") == p
                    ),
                    status=None,
                )
                if existing:
                    continue
                self.store.add_hypothesis(
                    kind="physical_property",
                    content={"concept": concept, "property": prop},
                    created_from={"source": "seed_hypothesis"},
                )
            for effect in data.get("causes", []):
                existing = self.store.find_matching(
                    kind="physical_cause",
                    predicate=lambda c, cn=concept, e=effect: (
                        c.get("concept") == cn and c.get("effect") == e
                    ),
                    status=None,
                )
                if existing:
                    continue
                self.store.add_hypothesis(
                    kind="physical_cause",
                    content={"concept": concept, "effect": effect},
                    created_from={"source": "seed_hypothesis"},
                )

        for korean, english in self.SEED_SPATIAL.items():
            existing = self.store.find_matching(
                kind="spatial_relation",
                predicate=lambda c, k=korean: c.get("relation") == k,
                status=None,
            )
            if existing:
                continue
            self.store.add_hypothesis(
                kind="spatial_relation",
                content={"relation": korean, "english": english},
                created_from={"source": "seed_hypothesis"},
            )

        for korean, english in self.SEED_TEMPORAL.items():
            existing = self.store.find_matching(
                kind="temporal_relation",
                predicate=lambda c, k=korean: c.get("relation") == k,
                status=None,
            )
            if existing:
                continue
            self.store.add_hypothesis(
                kind="temporal_relation",
                content={"relation": korean, "english": english},
                created_from={"source": "seed_hypothesis"},
            )

    def query_physical(self, concept):
        """물리적 상식 조회 (가설 기반)."""
        prop_hyps = self.store.find_matching(
            kind="physical_property",
            predicate=lambda c, cn=concept: c.get("concept") == cn,
            status="active",
        )
        cause_hyps = self.store.find_matching(
            kind="physical_cause",
            predicate=lambda c, cn=concept: c.get("concept") == cn,
            status="active",
        )

        properties = [h.content["property"] for h in prop_hyps]
        causes = [h.content["effect"] for h in cause_hyps]

        if properties or causes:
            return {
                "properties": properties,
                "causes": causes,
            }

        facts = self.knowledge.query_facts(subject=concept)
        if facts:
            return {
                "properties": [
                    f["object"] for f in facts if f["predicate"] == "has"
                ],
                "causes": [
                    f["object"] for f in facts if f["predicate"] == "causes"
                ],
            }
        return None

    def learn_physical(self, concept, properties=None, causes=None):
        """물리적 상식 학습 (가설 등록)."""
        added = []
        if properties:
            for prop in properties:
                existing = self.store.find_matching(
                    kind="physical_property",
                    predicate=lambda c, cn=concept, p=prop: (
                        c.get("concept") == cn and c.get("property") == p
                    ),
                    status=None,
                )
                if existing:
                    continue
                hyp = self.store.add_hypothesis(
                    kind="physical_property",
                    content={"concept": concept, "property": prop},
                    created_from={"source": "learning"},
                )
                added.append(hyp.id)
        if causes:
            for effect in causes:
                existing = self.store.find_matching(
                    kind="physical_cause",
                    predicate=lambda c, cn=concept, e=effect: (
                        c.get("concept") == cn and c.get("effect") == e
                    ),
                    status=None,
                )
                if existing:
                    continue
                hyp = self.store.add_hypothesis(
                    kind="physical_cause",
                    content={"concept": concept, "effect": effect},
                    created_from={"source": "learning"},
                )
                added.append(hyp.id)

        self.learned_facts.append({
            "concept": concept,
            "properties": properties,
            "causes": causes,
            "hypothesis_ids": added,
            "timestamp": int(time.time()),
        })
        return self.query_physical(concept)

    def is_possible(self, action, context=None):
        """물리적으로 가능한 행동인지 판단.

        구조적: 지식베이스에 (context, not-has, action) 사실이 있으면 불가능.
        """
        if not context:
            return {"possible": True, "reason": "물리적으로 가능"}

        not_has = self.knowledge.query_facts(
            subject=context, predicate="not-has", obj=action
        )
        if not_has:
            return {
                "possible": False,
                "reason": f"{context}는 {action}을 할 수 없다",
            }
        return {"possible": True, "reason": "물리적으로 가능"}

    def spatial_relation(self, a, b):
        """공간 관계 추론 (가설 기반)."""
        facts = self.knowledge.query_facts(subject=a)
        spatial_hyps = self.store.find_matching(
            kind="spatial_relation",
            predicate=lambda c: bool(c.get("relation")),
            status="active",
        )
        spatial_map = {
            h.content["relation"]: h.content.get("english")
            for h in spatial_hyps
        }
        for f in facts:
            if f["predicate"] in spatial_map and f["object"] == b:
                return {
                    "relation": f["predicate"],
                    "english": spatial_map[f["predicate"]],
                    "confidence": f.get("confidence", 0.5),
                }
        return None

    def temporal_relation(self, a, b):
        """시간 관계 추론 (가설 기반)."""
        facts = self.knowledge.query_facts(subject=a)
        temporal_hyps = self.store.find_matching(
            kind="temporal_relation",
            predicate=lambda c: bool(c.get("relation")),
            status="active",
        )
        temporal_map = {
            h.content["relation"]: h.content.get("english")
            for h in temporal_hyps
        }
        for f in facts:
            if f["predicate"] in temporal_map and f["object"] == b:
                return {
                    "relation": f["predicate"],
                    "english": temporal_map[f["predicate"]],
                    "confidence": f.get("confidence", 0.5),
                }
        return None

    def predict_next(self, event):
        """다음 사건 예측 (인과 기반)."""
        predictions = []
        facts = self.knowledge.query_facts(subject=event)
        for f in facts:
            if f["predicate"] == "causes":
                predictions.append({
                    "next": f["object"],
                    "confidence": f.get("confidence", 0.5),
                })
        predictions.sort(key=lambda x: -x["confidence"])
        return predictions[:3]

    def correct_physical(self, concept, property_name, holds):
        """사용자 정정: 개념이 속성을 가지는가."""
        hyps = self.store.find_matching(
            kind="physical_property",
            predicate=lambda c, cn=concept, p=property_name: (
                c.get("concept") == cn and c.get("property") == p
            ),
            status="active",
        )
        if not hyps:
            if holds:
                self.store.add_hypothesis(
                    kind="physical_property",
                    content={
                        "concept": concept,
                        "property": property_name,
                    },
                    created_from={"source": "user_correction"},
                )
            return {"corrected": True}
        records = self.loop.predict(hyps, {"concept": concept})
        self.loop.observe(
            records,
            {"type": "user_correction", "holds": holds},
            source="user_correction",
        )
        return {"corrected": True}

    def stats(self):
        prop_hyps = self.store.find_hypotheses(kind="physical_property")
        cause_hyps = self.store.find_hypotheses(kind="physical_cause")
        spatial_hyps = self.store.find_hypotheses(kind="spatial_relation")
        temporal_hyps = self.store.find_hypotheses(kind="temporal_relation")
        return {
            "physical_properties": sum(
                1 for h in prop_hyps if h.status == "active"
            ),
            "physical_causes": sum(
                1 for h in cause_hyps if h.status == "active"
            ),
            "spatial_relations": sum(
                1 for h in spatial_hyps if h.status == "active"
            ),
            "temporal_relations": sum(
                1 for h in temporal_hyps if h.status == "active"
            ),
            "learned_facts": len(self.learned_facts),
        }

    def close(self):
        if self._owns_store:
            self.store.close()