"""Intuition — 가설 기반 빠른 판단.

기존(통계): trigger→response_type 패턴 카운트, confidence = 0.3 + count*0.05
신규(가설): "trigger T → response_type R" 가설 → 예측 → 검증 → 수정

가설 생성:
- 관찰: 첫 단어 T로 시작하는 발화가 응답 유형 R로 처리됨
- 사용자 정정: "이건 질문이야" 등

가설 선택:
- 빈도 아님. "현재 입력의 trigger와 일치하는 활성 가설이 있는가"로만.
"""
from .hypothesis import (
    HypothesisStore, LearningLoop, Predictor, Verifier,
    DirectBlameAssigner, Repairer,
)


class IntuitionPredictor(Predictor):
    """가설 "trigger → response_type"을 발화에 적용."""

    def predict(self, hypothesis, input_data):
        query = input_data.get("query", "")
        if not query:
            return None
        trigger = hypothesis.content.get("trigger")
        if not trigger:
            return None
        words = query.split()
        if not words:
            return None
        if words[0] != trigger:
            return None
        return {
            "trigger": trigger,
            "response_type": hypothesis.content.get("response_type"),
            "applies": True,
        }


class IntuitionVerifier(Verifier):
    """예측 검증."""

    def verify(self, prediction, observation):
        obs_type = observation.get("type")
        if obs_type in ("actual_response_type", "user_correction"):
            expected = observation.get("response_type")
            got = prediction.get("response_type")
            return {
                "correct": expected == got,
                "evidence": {"expected": expected, "got": got},
            }
        return {"correct": True, "evidence": None}


class IntuitionRepairer(Repairer):
    """실패한 가설 수정."""

    def repair(self, culprit, failure_context):
        obs = failure_context.get("observation", {})
        obs_type = obs.get("type")
        actions = []

        if obs_type in ("actual_response_type", "user_correction"):
            expected = obs.get("response_type")
            trigger = culprit.content.get("trigger")
            current = culprit.content.get("response_type")
            if expected and expected != current:
                actions.append({
                    "action": "retire",
                    "reason": (
                        f"expected '{expected}' not '{current}' "
                        f"for trigger '{trigger}'"
                    ),
                })
                actions.append({
                    "action": "spawn",
                    "new_hypotheses": [{
                        "kind": "trigger_response",
                        "content": {
                            "trigger": trigger,
                            "response_type": expected,
                        },
                    }],
                    "reason": f"new mapping {trigger} → {expected}",
                })

        return actions


class IntuitionEngine:
    """가설 기반 직관 엔진."""

    def __init__(self, knowledge, episodic, skill_system=None,
                 hypothesis_store=None, **kwargs):
        self.knowledge = knowledge
        self.episodic = episodic
        self.skill_system = skill_system
        self.store = hypothesis_store or HypothesisStore("hypotheses.db")
        self._owns_store = hypothesis_store is None
        self.loop = LearningLoop(
            self.store,
            IntuitionPredictor(),
            IntuitionVerifier(),
            DirectBlameAssigner(),
            IntuitionRepairer(),
        )
        self._active_map_cache = None

    # --- 관찰 ---

    def learn_pattern(self, trigger, response):
        """패턴 학습: trigger → response."""
        existing = self.store.find_matching(
            kind="trigger_response",
            predicate=lambda c, t=trigger, r=response: (
                c.get("trigger") == t and c.get("response_type") == r
            ),
            status=None,
        )
        if existing:
            return {
                "pattern": f"{trigger}→{response}",
                "hypothesis_id": existing[0].id,
            }
        hyp = self.store.add_hypothesis(
            kind="trigger_response",
            content={"trigger": trigger, "response_type": response},
            created_from={"source": "observation"},
        )
        self._invalidate_cache()
        return {
            "pattern": f"{trigger}→{response}",
            "hypothesis_id": hyp.id,
        }

    def learn_from_episodes(self, min_count=3):
        """에피소드에서 패턴 학습.

        min_count 인자는 호환성용. 통계로는 쓰지 않음.
        에피소드에서 관찰된 trigger-response 쌍을 가설로 추가.
        """
        episodes = self.episodic.recall_recent(limit=100)
        learned = 0
        for ep in episodes:
            user_text = ep.get("user_text", "")
            if not user_text:
                continue
            words = user_text.split()
            if not words:
                continue
            trigger = words[0]
            response_type = "question" if "?" in user_text else "statement"
            existing = self.store.find_matching(
                kind="trigger_response",
                predicate=lambda c, t=trigger, r=response_type: (
                    c.get("trigger") == t and c.get("response_type") == r
                ),
                status=None,
            )
            if existing:
                continue
            self.store.add_hypothesis(
                kind="trigger_response",
                content={"trigger": trigger, "response_type": response_type},
                created_from={
                    "source": "episode",
                    "user_text": user_text[:100],
                },
            )
            learned += 1
        self._invalidate_cache()
        return {"learned": learned}

    # --- 적용 ---

    def _get_active_map(self):
        if self._active_map_cache is None:
            hyps = self.store.find_matching(
                kind="trigger_response",
                predicate=lambda c: bool(c.get("trigger")),
                status="active",
            )
            self._active_map_cache = {
                h.content["trigger"]: h.content["response_type"]
                for h in hyps
            }
        return self._active_map_cache

    def _invalidate_cache(self):
        self._active_map_cache = None

    def quick_judge(self, query):
        """빠른 판단: 이 발화에 어떻게 답할지."""
        words = query.split()
        if not words:
            return {"judgment": "empty", "confidence": 0.0}

        trigger = words[0]
        active_map = self._get_active_map()
        if trigger in active_map:
            return {
                "judgment": active_map[trigger],
                "confidence": 0.7,
                "based_on": f"가설: '{trigger}' → '{active_map[trigger]}'",
            }

        if "?" in query:
            return {
                "judgment": "question",
                "confidence": 0.5,
                "based_on": "물음표",
            }
        return {
            "judgment": "statement",
            "confidence": 0.5,
            "based_on": "기본",
        }

    def record_outcome(self, query, actual_response_type,
                       source="prediction_observation"):
        """실제 응답 유형 관찰 → 예측 검증."""
        words = query.split()
        if not words:
            return {"verified": False}
        trigger = words[0]
        hyps = self.store.find_matching(
            kind="trigger_response",
            predicate=lambda c, t=trigger: c.get("trigger") == t,
            status="active",
        )
        if not hyps:
            return {"verified": False}
        records = self.loop.predict(hyps, {"query": query})
        self.loop.observe(
            records,
            {
                "type": "actual_response_type",
                "response_type": actual_response_type,
            },
            source=source,
        )
        self._invalidate_cache()
        return {"verified": True, "count": len(records)}

    def correct(self, query, response_type):
        """사용자 정정: 이 발화는 response_type이다."""
        words = query.split()
        if not words:
            return {"corrected": False}
        trigger = words[0]
        hyps = self.store.find_matching(
            kind="trigger_response",
            predicate=lambda c, t=trigger: c.get("trigger") == t,
            status="active",
        )
        if hyps:
            records = self.loop.predict(hyps, {"query": query})
            self.loop.observe(
                records,
                {
                    "type": "user_correction",
                    "response_type": response_type,
                },
                source="user_correction",
            )
        else:
            self.store.add_hypothesis(
                kind="trigger_response",
                content={
                    "trigger": trigger,
                    "response_type": response_type,
                },
                created_from={
                    "source": "user_correction",
                    "query": query[:100],
                },
            )
        self._invalidate_cache()
        return {"corrected": True}

    def gut_feeling(self, concept):
        """개념에 대한 직관.

        통계(사실 수, 신뢰도 평균) 대신:
        - 개념이 knowledge_store에 존재하는가
        - 개념 관련 사실이 모순 없이 존재하는가
        """
        concept_obj = self.knowledge.get_concept(concept)
        facts = self.knowledge.query_facts(subject=concept)
        if not facts and not concept_obj:
            return {"feeling": "unknown", "confidence": 0.2}
        if facts:
            contradictions = self.knowledge.find_contradictions()
            has_contradiction = any(
                c.get("subject") == concept for c in contradictions
            )
            if has_contradiction:
                return {"feeling": "uncertain", "confidence": 0.3}
            return {"feeling": "familiar", "confidence": 0.7}
        return {"feeling": "neutral", "confidence": 0.5}

    def should_trust(self, judgment):
        """판단을 신뢰할지.

        통계적 임계값 대신:
        - 판단 근거가 활성 가설인가?
        """
        based_on = judgment.get("based_on", "")
        return based_on.startswith("가설:")

    def stats(self):
        hyps = self.store.find_hypotheses(kind="trigger_response")
        return {
            "total_patterns": len(hyps),
            "active": sum(1 for h in hyps if h.status == "active"),
            "suspect": sum(1 for h in hyps if h.status == "suspect"),
            "retired": sum(1 for h in hyps if h.status == "retired"),
            "top_patterns": [
                (f"{h.content['trigger']}→{h.content['response_type']}", 1)
                for h in hyps if h.status == "active"
            ][:5],
        }

    def close(self):
        if self._owns_store:
            self.store.close()