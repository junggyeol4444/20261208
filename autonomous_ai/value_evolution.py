"""Value evolution — 가설 기반 가치관 진화.

기존(통계): 성공률 기반 가중치 조정, 키워드 매칭으로 관련 가치 찾기
신규(가설): "가치 V의 가중치는 W" 가설 → 예측 → 검증 → 수정

가설:
- kind="value_weight", content={"value": V, "weight": W}
- kind="action_value", content={"action_pattern": P, "value": V}
- kind="value_conflict", content={"value_a": A, "value_b": B}

관련 가치 찾기 (하드코딩 keyword_map 제거):
- 가치 이름이 행동에 등장하면 관련
- action_value 가설에 등록된 패턴이 행동에 등장하면 관련
"""
import time
from collections import defaultdict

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
        weight = hypothesis.content.get("weight")
        if not value:
            return None
        if value not in action:
            return None
        return {
            "value": value,
            "weight": weight,
            "action": action,
            "applies": True,
        }


class ValueVerifier(Verifier):
    """예측 검증."""

    def verify(self, prediction, observation):
        obs_type = observation.get("type")
        if obs_type == "user_feedback":
            feedback = observation.get("feedback")
            if feedback == "positive":
                return {"correct": True, "evidence": {"feedback": "positive"}}
            if feedback == "negative":
                return {"correct": False, "evidence": {"feedback": "negative"}}
        if obs_type == "user_correction":
            expected_weight = observation.get("weight")
            got_weight = prediction.get("weight")
            return {
                "correct": expected_weight == got_weight,
                "evidence": {"expected": expected_weight, "got": got_weight},
            }
        return {"correct": True, "evidence": None}


class ValueRepairer(Repairer):
    """실패한 가설 수정."""

    def repair(self, culprit, failure_context):
        obs = failure_context.get("observation", {})
        obs_type = obs.get("type")
        actions = []

        if obs_type == "user_feedback":
            feedback = obs.get("feedback")
            if feedback == "negative":
                current_weight = culprit.content.get("weight", 0.5)
                new_weight = max(0.1, current_weight - 0.1)
                actions.append({
                    "action": "replace",
                    "new_content": {
                        "value": culprit.content.get("value"),
                        "weight": round(new_weight, 3),
                    },
                    "reason": "negative feedback: lower weight",
                })
        elif obs_type == "user_correction":
            expected = obs.get("weight")
            if expected is not None:
                actions.append({
                    "action": "replace",
                    "new_content": {
                        "value": culprit.content.get("value"),
                        "weight": expected,
                    },
                    "reason": "user correction of weight",
                })

        return actions


class ValueEvolution:
    """가설 기반 가치관 진화."""

    def __init__(self, jarvis_ref, hypothesis_store=None, **kwargs):
        self.jarvis = jarvis_ref
        self.store = hypothesis_store or HypothesisStore("hypotheses.db")
        self._owns_store = hypothesis_store is None
        self.loop = LearningLoop(
            self.store,
            ValuePredictor(),
            ValueVerifier(),
            DirectBlameAssigner(),
            ValueRepairer(),
        )
        self.evolution_log = []
        self.value_conflicts = []
        self._init_from_existing()

    def _init_from_existing(self):
        """기존 ValueSystem에서 가치를 가설로 초기화."""
        try:
            existing = self.jarvis.values.values
            for name, weight in existing.items():
                hyps = self.store.find_matching(
                    kind="value_weight",
                    predicate=lambda c, n=name: c.get("value") == n,
                    status=None,
                )
                if hyps:
                    continue
                self.store.add_hypothesis(
                    kind="value_weight",
                    content={"value": name, "weight": weight},
                    created_from={"source": "initialization"},
                )
        except Exception:
            pass

    def _get_value_weight(self, name):
        hyps = self.store.find_matching(
            kind="value_weight",
            predicate=lambda c, n=name: c.get("value") == n,
            status="active",
        )
        if not hyps:
            return None
        return hyps[0].content.get("weight")

    def _set_value_weight(self, name, weight):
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
        try:
            self.jarvis.values.values[name] = weight
        except Exception:
            pass

    def _find_related_values(self, action):
        """행동과 관련된 가치 찾기 (구조적).

        하드코딩 keyword_map 없음.
        가치 이름이 행동에 등장하거나,
        action_value 가설에 등록된 패턴이 행동에 등장하면 관련.
        """
        related = []
        hyps = self.store.find_matching(
            kind="value_weight",
            predicate=lambda c: bool(c.get("value")),
            status="active",
        )
        for h in hyps:
            value = h.content.get("value")
            if value and value in action:
                related.append(value)

        action_hyps = self.store.find_matching(
            kind="action_value",
            predicate=lambda c: bool(c.get("action_pattern")),
            status="active",
        )
        for h in action_hyps:
            pattern = h.content.get("action_pattern")
            if pattern and pattern in action:
                value = h.content.get("value")
                if value and value not in related:
                    related.append(value)

        return related

    def register_action_value(self, action_pattern, value):
        """행동 패턴과 가치의 관계 등록."""
        existing = self.store.find_matching(
            kind="action_value",
            predicate=lambda c, p=action_pattern, v=value: (
                c.get("action_pattern") == p and c.get("value") == v
            ),
            status=None,
        )
        if existing:
            return {"registered": False, "reason": "이미 존재"}
        self.store.add_hypothesis(
            kind="action_value",
            content={"action_pattern": action_pattern, "value": value},
            created_from={"source": "manual_registration"},
        )
        return {"registered": True}

    def reinforce_value(self, name, amount=0.05):
        current = self._get_value_weight(name)
        if current is None:
            current = 0.5
        new_weight = min(1.0, current + amount)
        self._set_value_weight(name, round(new_weight, 3))
        return {
            "reinforced": True,
            "value": name,
            "weight": round(new_weight, 3),
        }

    def weaken_value(self, name, amount=0.03):
        current = self._get_value_weight(name)
        if current is None:
            return {"weakened": False, "reason": "가치 없음"}
        new_weight = max(0.1, current - amount)
        self._set_value_weight(name, round(new_weight, 3))
        return {
            "weakened": True,
            "value": name,
            "weight": round(new_weight, 3),
        }

    def evolve_from_action(self, action, outcome, success=True):
        related = self._find_related_values(action)
        if not related:
            return {"evolved": False, "reason": "관련 가치 없음"}

        evolved = []
        for value_name in related:
            hyps = self.store.find_matching(
                kind="value_weight",
                predicate=lambda c, n=value_name: c.get("value") == n,
                status="active",
            )
            if not hyps:
                continue
            records = self.loop.predict(hyps, {"action": action})
            self.loop.observe(
                records,
                {
                    "type": "user_feedback",
                    "feedback": "positive" if success else "negative",
                },
                source="prediction_observation",
            )
            evolved.append({
                "value": value_name,
                "action": "reinforce" if success else "weaken",
            })

        result = {
            "action": action,
            "outcome": outcome,
            "success": success,
            "evolved": evolved,
            "timestamp": int(time.time()),
        }
        self.evolution_log.append(result)
        return result

    def evolve_from_dialogue(self, max_episodes=10):
        evolved = 0
        try:
            episodes = self.jarvis.episodic.recall_recent(limit=max_episodes)
            for ep in episodes:
                user_text = ep.get("user_text", "")
                jarvis_text = ep.get("jarvis_text", "")

                feedback = None
                if any(w in user_text for w in ("고마", "좋아", "최고", "잘했")):
                    feedback = "positive"
                elif any(w in user_text for w in ("아니", "틀려", "잘못")):
                    feedback = "negative"

                if feedback:
                    related = self._find_related_values(jarvis_text)
                    for v in related:
                        hyps = self.store.find_matching(
                            kind="value_weight",
                            predicate=lambda c, n=v: c.get("value") == n,
                            status="active",
                        )
                        if not hyps:
                            continue
                        records = self.loop.predict(hyps, {"action": jarvis_text})
                        self.loop.observe(
                            records,
                            {"type": "user_feedback", "feedback": feedback},
                            source="prediction_observation",
                        )
                        evolved += 1
        except Exception:
            pass

        return {
            "evolved": evolved,
            "timestamp": int(time.time()),
        }

    def discover_new_value(self, name, description=None, initial_weight=0.4):
        existing = self.store.find_matching(
            kind="value_weight",
            predicate=lambda c, n=name: c.get("value") == n,
            status=None,
        )
        if existing:
            return {
                "discovered": False,
                "reason": "이미 존재",
                "value": name,
                "weight": existing[0].content.get("weight"),
            }
        self.store.add_hypothesis(
            kind="value_weight",
            content={"value": name, "weight": initial_weight},
            created_from={
                "source": "discovery",
                "description": description,
            },
        )
        try:
            self.jarvis.values.values[name] = initial_weight
        except Exception:
            pass
        return {
            "discovered": True,
            "value": name,
            "weight": initial_weight,
        }

    def discover_from_patterns(self, min_frequency=3):
        """패턴에서 새 가치 발견.

        min_frequency 인자는 호환성용. 통계로는 쓰지 않음.
        구조적 기준: 서로 다른 에피소드 2개 이상에서 등장하는 단어.
        """
        discovered = []
        try:
            import re
            episodes = self.jarvis.episodic.recall_recent(limit=50)
            word_episodes = defaultdict(set)
            for idx, ep in enumerate(episodes):
                user_text = ep.get("user_text", "")
                for w in re.findall(r"[가-힣A-Za-z]{2,}", user_text):
                    word_episodes[w].add(idx)

            for word, ep_ids in word_episodes.items():
                if len(ep_ids) < 2:
                    continue
                if len(word) < 3:
                    continue
                existing = self.store.find_matching(
                    kind="value_weight",
                    predicate=lambda c, n=f"value_{word}": c.get("value") == n,
                    status=None,
                )
                if existing:
                    continue
                r = self.discover_new_value(
                    name=f"value_{word}",
                    description=(
                        f"대화에서 반복 등장: '{word}' "
                        f"({len(ep_ids)}개 에피소드)"
                    ),
                    initial_weight=0.3,
                )
                if r["discovered"]:
                    discovered.append(r)
        except Exception:
            pass

        return {
            "discovered": len(discovered),
            "values": discovered,
            "timestamp": int(time.time()),
        }

    def register_conflict(self, value_a, value_b):
        """가치 충돌 쌍 등록."""
        existing = self.store.find_matching(
            kind="value_conflict",
            predicate=lambda c, a=value_a, b=value_b: (
                (c.get("value_a") == a and c.get("value_b") == b)
                or (c.get("value_a") == b and c.get("value_b") == a)
            ),
            status=None,
        )
        if existing:
            return {"registered": False, "reason": "이미 존재"}
        self.store.add_hypothesis(
            kind="value_conflict",
            content={"value_a": value_a, "value_b": value_b},
            created_from={"source": "manual_registration"},
        )
        return {"registered": True}

    def detect_conflicts(self, threshold=0.15):
        """가치 충돌 감지.

        반대 가치 쌍은 하드코딩 대신 value_conflict 가설로 판단.
        """
        conflicts = []
        conflict_hyps = self.store.find_matching(
            kind="value_conflict",
            predicate=lambda c: (
                bool(c.get("value_a")) and bool(c.get("value_b"))
            ),
            status="active",
        )
        for h in conflict_hyps:
            a = h.content.get("value_a")
            b = h.content.get("value_b")
            wa = self._get_value_weight(a)
            wb = self._get_value_weight(b)
            if wa is None or wb is None:
                continue
            diff = abs(wa - wb)
            if diff < threshold:
                conflicts.append({
                    "value_a": a,
                    "value_b": b,
                    "weight_a": wa,
                    "weight_b": wb,
                    "diff": round(diff, 3),
                    "reason": "비슷한 가중치를 가진 반대 가치",
                })
        self.value_conflicts.extend(conflicts)
        return {
            "conflicts": conflicts,
            "count": len(conflicts),
        }

    def resolve_conflict(self, value_a, value_b, winner=None):
        wa = self._get_value_weight(value_a)
        wb = self._get_value_weight(value_b)
        if wa is None or wb is None:
            return {"resolved": False, "reason": "가치 없음"}

        if winner is None:
            winner = value_a if wa >= wb else value_b
        loser = value_b if winner == value_a else value_a

        self.reinforce_value(winner, amount=0.05)
        self.weaken_value(loser, amount=0.05)

        return {
            "resolved": True,
            "winner": winner,
            "loser": loser,
            "timestamp": int(time.time()),
        }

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
            self._set_value_weight(value_name, weight)
        return {"corrected": True, "value": value_name, "weight": weight}

    def auto_evolve(self):
        results = {}
        results["from_dialogue"] = self.evolve_from_dialogue(max_episodes=10)
        results["discovered"] = self.discover_from_patterns(min_frequency=3)
        results["conflicts"] = self.detect_conflicts()

        resolved = 0
        for c in results["conflicts"]["conflicts"]:
            r = self.resolve_conflict(c["value_a"], c["value_b"])
            if r.get("resolved"):
                resolved += 1

        summary = {
            "timestamp": int(time.time()),
            "evolved_from_dialogue": results["from_dialogue"]["evolved"],
            "new_values_discovered": results["discovered"]["discovered"],
            "conflicts_found": results["conflicts"]["count"],
            "conflicts_resolved": resolved,
            "details": results,
        }
        self.evolution_log.append(summary)
        return summary

    def get_top_values(self, limit=5):
        hyps = self.store.find_matching(
            kind="value_weight",
            predicate=lambda c: bool(c.get("value")),
            status="active",
        )
        ranked = sorted(
            hyps,
            key=lambda h: -h.content.get("weight", 0),
        )
        return [
            {"value": h.content["value"], "weight": h.content["weight"]}
            for h in ranked[:limit]
        ]

    def get_weak_values(self, limit=5):
        hyps = self.store.find_matching(
            kind="value_weight",
            predicate=lambda c: bool(c.get("value")),
            status="active",
        )
        ranked = sorted(
            hyps,
            key=lambda h: h.content.get("weight", 0),
        )
        return [
            {"value": h.content["value"], "weight": h.content["weight"]}
            for h in ranked[:limit]
        ]

    def get_value(self, name):
        weight = self._get_value_weight(name)
        if weight is None:
            return None
        return {"value": name, "weight": weight}

    def stats(self):
        hyps = self.store.find_hypotheses(kind="value_weight")
        return {
            "total_values": sum(1 for h in hyps if h.status == "active"),
            "total_hypotheses": len(hyps),
            "active": sum(1 for h in hyps if h.status == "active"),
            "suspect": sum(1 for h in hyps if h.status == "suspect"),
            "retired": sum(1 for h in hyps if h.status == "retired"),
            "total_conflicts": len(self.value_conflicts),
            "evolution_cycles": len(self.evolution_log),
            "top_values": self.get_top_values(limit=3),
            "recent": self.evolution_log[-1] if self.evolution_log else None,
        }

    def close(self):
        if self._owns_store:
            self.store.close()