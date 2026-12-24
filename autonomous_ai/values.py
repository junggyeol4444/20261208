"""Values — 가설 기반 가치관.

기존(하드코딩): DEFAULT_VALUES 8개, 반대 가치 매핑
신규(가설): "가치 V의 가중치는 W" 가설 → 예측 → 검증 → 수정
"""
import time

from .hypothesis import (
    HypothesisStore, LearningLoop, Predictor, Verifier,
    DirectBlameAssigner, Repairer,
)


class ValuePredictor(Predictor):
    """가설 "가치 V의 가중치는 W"를 행동에 적용."""

    def predict(self, hypothesis, input_data):
        action = input_data.get("action", "")
        if not action:
            return None
        value = hypothesis.content.get("value")
        if not value or value not in action:
            return None
        return {
            "value": value,
            "weight": hypothesis.content.get("weight"),
            "applies": True,
        }


class ValueVerifier(Verifier):
    """예측 검증."""

    def verify(self, prediction, observation):
        obs_type = observation.get("type")
        if obs_type == "user_correction":
            return {
                "correct": (
                    observation.get("weight") == prediction.get("weight")
                ),
                "evidence": {
                    "expected": observation.get("weight"),
                    "got": prediction.get("weight"),
                },
            }
        return {"correct": True, "evidence": None}


class ValueRepairer(Repairer):
    """실패한 가설 수정."""

    def repair(self, culprit, failure_context):
        obs = failure_context.get("observation", {})
        obs_type = obs.get("type")
        actions = []
        if obs_type == "user_correction":
            expected = obs.get("weight")
            if (
                expected is not None
                and expected != culprit.content.get("weight")
            ):
                actions.append({
                    "action": "replace",
                    "new_content": {
                        "value": culprit.content.get("value"),
                        "weight": expected,
                    },
                    "reason": "user correction of weight",
                })
        return actions


class ValueSystem:
    """가설 기반 가치관."""

    SEED_VALUES = {
        "truth": 0.9,
        "helpfulness": 0.85,
        "honesty": 0.9,
        "curiosity": 0.7,
        "safety": 0.8,
        "growth": 0.7,
        "respect": 0.8,
        "creativity": 0.6,
    }

    def __init__(self, values=None, hypothesis_store=None, **kwargs):
        self.store = hypothesis_store or HypothesisStore("hypotheses.db")
        self._owns_store = hypothesis_store is None
        self.loop = LearningLoop(
            self.store,
            ValuePredictor(),
            ValueVerifier(),
            DirectBlameAssigner(),
            ValueRepairer(),
        )
        self.decisions = []
        self._init_seed_hypotheses()
        if values:
            for name, weight in values.items():
                self._set_weight(name, weight)

    def _init_seed_hypotheses(self):
        """씨앗 가설 초기화 (사용자 정정으로 수정 가능)."""
        for name, weight in self.SEED_VALUES.items():
            existing = self.store.find_matching(
                kind="value_weight",
                predicate=lambda c, n=name: c.get("value") == n,
                status=None,
            )
            if existing:
                continue
            self.store.add_hypothesis(
                kind="value_weight",
                content={"value": name, "weight": weight},
                created_from={"source": "seed_hypothesis"},
            )

    def _get_weight(self, name):
        hyps = self.store.find_matching(
            kind="value_weight",
            predicate=lambda c, n=name: c.get("value") == n,
            status="active",
        )
        if not hyps:
            return None
        return hyps[0].content.get("weight")

    def _set_weight(self, name, weight):
        hyps = self.store.find_matching(
            kind="value_weight",
            predicate=lambda c, n=name: c.get("value") == n,
            status="active",
        )
        if hyps:
            hyp = hyps[0]
            self.store.update_content(
                hyp.id,
                {"value": name, "weight": weight},
            )
            self.store.record_repair(
                hyp.id, "replace", hyp.content,
                {"value": name, "weight": weight},
                "weight updated",
            )
        else:
            self.store.add_hypothesis(
                kind="value_weight",
                content={"value": name, "weight": weight},
                created_from={"source": "new_value"},
            )

    @property
    def values(self):
        """호환성: 활성 value_weight 가설의 dict."""
        hyps = self.store.find_matching(
            kind="value_weight",
            predicate=lambda c: bool(c.get("value")),
            status="active",
        )
        return {
            h.content["value"]: h.content.get("weight", 0.5)
            for h in hyps
        }

    @values.setter
    def values(self, new_values):
        for name, weight in new_values.items():
            self._set_weight(name, weight)

    def prioritize(self, options):
        scored = []
        for option in options:
            score = 0.0
            for value_name, value_weight in self.values.items():
                if value_name in option.lower():
                    score += value_weight
            scored.append({
                "option": option,
                "score": round(score, 3),
            })
        scored.sort(key=lambda x: -x["score"])
        return scored

    def evaluate_action(self, action, context=None):
        """행동 평가 (구조적)."""
        supports = []
        for value_name, weight in self.values.items():
            if value_name in action:
                supports.append({
                    "value": value_name,
                    "weight": weight,
                })

        verdict = "neutral"
        if supports:
            verdict = "aligned_with_values"

        decision = {
            "action": action,
            "verdict": verdict,
            "supports": supports,
            "conflicts": [],
            "timestamp": int(time.time()),
        }
        self.decisions.append(decision)
        return decision

    def adjust_value(self, value_name, delta):
        current = self._get_weight(value_name)
        if current is None:
            return None
        new = max(0.0, min(1.0, current + delta))
        self._set_weight(value_name, new)
        return {"value": value_name, "old": current, "new": new}

    def get_top_values(self, limit=3):
        vals = self.values
        sorted_vals = sorted(vals.items(), key=lambda x: -x[1])
        return [
            {"value": v, "weight": round(w, 3)}
            for v, w in sorted_vals[:limit]
        ]

    def correct(self, value_name, weight):
        """사용자 정정: 이 가치의 가중치는 weight."""
        hyps = self.store.find_matching(
            kind="value_weight",
            predicate=lambda c, n=value_name: c.get("value") == n,
            status="active",
        )
        if hyps:
            records = self.loop.predict(hyps, {"action": value_name})
            self.loop.observe(
                records,
                {"type": "user_correction", "weight": weight},
                source="user_correction",
            )
        else:
            self._set_weight(value_name, weight)
        return {
            "corrected": True,
            "value": value_name,
            "weight": weight,
        }

    def stats(self):
        hyps = self.store.find_hypotheses(kind="value_weight")
        return {
            "values": {k: round(v, 3) for k, v in self.values.items()},
            "top": self.get_top_values(),
            "decisions": len(self.decisions),
            "total_hypotheses": len(hyps),
            "active": sum(1 for h in hyps if h.status == "active"),
        }

    def close(self):
        if self._owns_store:
            self.store.close()