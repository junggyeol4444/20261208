"""Personality — 가설 기반 성격.

기존(하드코딩): Big Five 초기값, 응답 스타일 규칙
신규(가설): "특성 T의 수준은 L" 가설 → 예측 → 검증 → 수정

가설:
- kind="personality_trait", content={"trait": T, "level": L}
"""
import time

from .hypothesis import (
    HypothesisStore, LearningLoop, Predictor, Verifier,
    DirectBlameAssigner, Repairer,
)


class PersonalityPredictor(Predictor):
    """가설 "특성 T의 수준은 L"을 입력에 적용."""

    def predict(self, hypothesis, input_data):
        trait = input_data.get("trait")
        if not trait:
            return None
        if trait != hypothesis.content.get("trait"):
            return None
        return {
            "trait": trait,
            "level": hypothesis.content.get("level"),
            "applies": True,
        }


class PersonalityVerifier(Verifier):
    """예측 검증."""

    def verify(self, prediction, observation):
        obs_type = observation.get("type")
        if obs_type == "user_correction":
            return {
                "correct": (
                    observation.get("level") == prediction.get("level")
                ),
                "evidence": {
                    "expected": observation.get("level"),
                    "got": prediction.get("level"),
                },
            }
        return {"correct": True, "evidence": None}


class PersonalityRepairer(Repairer):
    """실패한 가설 수정."""

    def repair(self, culprit, failure_context):
        obs = failure_context.get("observation", {})
        obs_type = obs.get("type")
        actions = []
        if obs_type == "user_correction":
            expected = obs.get("level")
            if (
                expected is not None
                and expected != culprit.content.get("level")
            ):
                actions.append({
                    "action": "replace",
                    "new_content": {
                        "trait": culprit.content.get("trait"),
                        "level": expected,
                    },
                    "reason": "user correction of trait level",
                })
        return actions


class Personality:
    """가설 기반 성격."""

    SEED_TRAITS = {
        "openness": 0.7,
        "conscientiousness": 0.6,
        "extraversion": 0.5,
        "agreeableness": 0.7,
        "neuroticism": 0.3,
    }

    def __init__(self, traits=None, hypothesis_store=None, **kwargs):
        self.store = hypothesis_store or HypothesisStore("hypotheses.db")
        self._owns_store = hypothesis_store is None
        self.loop = LearningLoop(
            self.store,
            PersonalityPredictor(),
            PersonalityVerifier(),
            DirectBlameAssigner(),
            PersonalityRepairer(),
        )
        self.history = []
        self._init_seed_hypotheses()
        if traits:
            for trait, level in traits.items():
                self._set_trait(trait, level)

    def _init_seed_hypotheses(self):
        """씨앗 가설 초기화 (사용자 정정으로 수정 가능)."""
        for trait, level in self.SEED_TRAITS.items():
            existing = self.store.find_matching(
                kind="personality_trait",
                predicate=lambda c, t=trait: c.get("trait") == t,
                status=None,
            )
            if existing:
                continue
            self.store.add_hypothesis(
                kind="personality_trait",
                content={"trait": trait, "level": level},
                created_from={"source": "seed_hypothesis"},
            )

    def _get_trait(self, trait):
        hyps = self.store.find_matching(
            kind="personality_trait",
            predicate=lambda c, t=trait: c.get("trait") == t,
            status="active",
        )
        if not hyps:
            return None
        return hyps[0].content.get("level")

    def _set_trait(self, trait, level):
        hyps = self.store.find_matching(
            kind="personality_trait",
            predicate=lambda c, t=trait: c.get("trait") == t,
            status="active",
        )
        if hyps:
            hyp = hyps[0]
            self.store.update_content(
                hyp.id,
                {"trait": trait, "level": level},
            )
            self.store.record_repair(
                hyp.id, "replace", hyp.content,
                {"trait": trait, "level": level},
                "trait level updated",
            )
        else:
            self.store.add_hypothesis(
                kind="personality_trait",
                content={"trait": trait, "level": level},
                created_from={"source": "new_trait"},
            )

    @property
    def traits(self):
        """호환성: 활성 personality_trait 가설의 dict."""
        hyps = self.store.find_matching(
            kind="personality_trait",
            predicate=lambda c: bool(c.get("trait")),
            status="active",
        )
        return {
            h.content["trait"]: h.content.get("level", 0.5)
            for h in hyps
        }

    @traits.setter
    def traits(self, new_traits):
        for trait, level in new_traits.items():
            self._set_trait(trait, level)

    def adjust(self, trait, delta):
        """성격 조정 (경험 기반)."""
        current = self._get_trait(trait)
        if current is None:
            return None
        new = max(0.0, min(1.0, current + delta))
        self._set_trait(trait, new)
        self.history.append({
            "trait": trait,
            "old": current,
            "new": new,
            "timestamp": int(time.time()),
        })
        return new

    def style_response(self, text, context=None):
        """성격에 따라 응답 스타일 조정."""
        styled = text
        traits = self.traits

        if traits.get("openness", 0) > 0.7:
            styled = styled + " (더 궁금한 게 있으면 물어봐)"

        if traits.get("agreeableness", 0) > 0.7:
            styled = styled.replace("이다.", "이야.").replace("한다.", "해.")

        if traits.get("extraversion", 0) < 0.4:
            styled = styled.split(".")[0] + "."

        if traits.get("conscientiousness", 0) > 0.7 and context:
            styled = styled + f" (근거: {context})"

        return styled

    def get_mood_bias(self):
        traits = self.traits
        return {
            "optimism": (
                traits.get("agreeableness", 0.5) * 0.6
                + traits.get("openness", 0.5) * 0.4
            ),
            "caution": (
                traits.get("conscientiousness", 0.5) * 0.7
                + traits.get("neuroticism", 0.5) * 0.3
            ),
            "expressiveness": traits.get("extraversion", 0.5),
        }

    def describe(self):
        t = self.traits
        parts = []
        if t.get("openness", 0) > 0.7:
            parts.append("호기심 많음")
        if t.get("conscientiousness", 0) > 0.7:
            parts.append("체계적")
        if t.get("extraversion", 0) > 0.7:
            parts.append("활발함")
        elif t.get("extraversion", 0) < 0.4:
            parts.append("조용함")
        if t.get("agreeableness", 0) > 0.7:
            parts.append("친절함")
        if t.get("neuroticism", 0) > 0.6:
            parts.append("신중함")
        return ", ".join(parts) if parts else "균형 잡힘"

    def correct(self, trait, level):
        """사용자 정정: 이 특성의 수준은 level."""
        hyps = self.store.find_matching(
            kind="personality_trait",
            predicate=lambda c, t=trait: c.get("trait") == t,
            status="active",
        )
        if hyps:
            records = self.loop.predict(hyps, {"trait": trait})
            self.loop.observe(
                records,
                {"type": "user_correction", "level": level},
                source="user_correction",
            )
        else:
            self._set_trait(trait, level)
        return {"corrected": True, "trait": trait, "level": level}

    def stats(self):
        hyps = self.store.find_hypotheses(kind="personality_trait")
        return {
            "traits": {
                k: round(v, 3) for k, v in self.traits.items()
            },
            "description": self.describe(),
            "adjustments": len(self.history),
            "total_hypotheses": len(hyps),
            "active": sum(1 for h in hyps if h.status == "active"),
        }

    def close(self):
        if self._owns_store:
            self.store.close()