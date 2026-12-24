"""Skill — 가설 기반 기술 숙달.

기존(통계): 연습 횟수 기반 레벨, `0.1 * (1 - level)` 증가
신규(가설): "상황 C에서 기술 K가 유효" 가설 → 예측 → 검증 → 수정

가설:
- kind="skill", content={"name": K, "situation": C}

선택:
- 통계적 level 아님. "최근 성공 이력이 있는 활성 가설"을 선택.
- level 필드는 호환성용으로 "최근 성공 예측 수"만 노출 (선택에 안 씀).
"""
import time

from .hypothesis import (
    HypothesisStore, LearningLoop, Predictor, Verifier,
    DirectBlameAssigner, Repairer,
)


class SkillPredictor(Predictor):
    """가설 "상황 C에서 기술 K가 유효"를 입력에 적용."""

    def predict(self, hypothesis, input_data):
        situation = input_data.get("situation", "default")
        hyp_situation = hypothesis.content.get("situation", "default")
        if hyp_situation != situation:
            return None
        return {
            "name": hypothesis.content.get("name"),
            "situation": situation,
            "applies": True,
        }


class SkillVerifier(Verifier):
    """예측 검증."""

    def verify(self, prediction, observation):
        obs_type = observation.get("type")
        if obs_type in ("practice_result", "user_correction"):
            return {
                "correct": bool(observation.get("success", False)),
                "evidence": {"note": observation.get("note", "")},
            }
        return {"correct": True, "evidence": None}


class SkillRepairer(Repairer):
    """실패한 가설 수정."""

    def repair(self, culprit, failure_context):
        obs = failure_context.get("observation", {})
        obs_type = obs.get("type")
        actions = []

        if obs_type == "practice_result" and not obs.get("success", False):
            actions.append({
                "action": "suspect",
                "reason": "skill failed in this situation",
            })
        elif obs_type == "user_correction":
            if not obs.get("success", False):
                actions.append({
                    "action": "retire",
                    "reason": "user correction: skill not useful",
                })

        return actions


class SkillSystem:
    """가설 기반 기술 시스템."""

    def __init__(self, hypothesis_store=None, **kwargs):
        self.store = hypothesis_store or HypothesisStore("hypotheses.db")
        self._owns_store = hypothesis_store is None
        self.loop = LearningLoop(
            self.store,
            SkillPredictor(),
            SkillVerifier(),
            DirectBlameAssigner(),
            SkillRepairer(),
        )
        self.practice_log = []

    def ensure_skill(self, name, situation="default"):
        """기술 가설 조회/생성."""
        hyps = self.store.find_matching(
            kind="skill",
            predicate=lambda c, n=name, s=situation: (
                c.get("name") == n and c.get("situation") == s
            ),
            status=None,
        )
        if hyps:
            return hyps[0]
        return self.store.add_hypothesis(
            kind="skill",
            content={"name": name, "situation": situation},
            created_from={"source": "ensure_skill"},
        )

    def practice(self, skill_name, success=True, situation="default"):
        """기술 연습 → 가설 검증."""
        hyp = self.ensure_skill(skill_name, situation=situation)
        if hyp.status != "active":
            self.store.update_status(hyp.id, "active")
            self.store.record_repair(
                hyp.id, "adjust", hyp.content, None,
                "reactivated by practice",
            )
        records = self.loop.predict([hyp], {"situation": situation})
        self.loop.observe(
            records,
            {
                "type": "practice_result",
                "success": success,
                "note": f"skill={skill_name}",
            },
            source="prediction_observation",
        )
        self.practice_log.append({
            "skill": skill_name,
            "situation": situation,
            "success": success,
            "timestamp": int(time.time()),
        })
        return {
            "skill": skill_name,
            "situation": situation,
            "success": success,
        }

    def _recent_success_count(self, hid, limit=10):
        preds = self.store.get_predictions(hid, limit=limit)
        count = 0
        for p in preds:
            verdicts = self.store.get_verdicts(p["id"])
            if any(v["correct"] for v in verdicts):
                count += 1
        return count

    def _has_recent_success(self, hid, limit=5):
        return self._recent_success_count(hid, limit=limit) > 0

    def get_level(self, skill_name, situation="default"):
        """호환성: 최근 성공 예측 수 / 10 (0~1 스케일)."""
        hyps = self.store.find_matching(
            kind="skill",
            predicate=lambda c, n=skill_name, s=situation: (
                c.get("name") == n and c.get("situation") == s
            ),
            status="active",
        )
        if not hyps:
            return 0.0
        count = self._recent_success_count(hyps[0].id, limit=10)
        return round(min(1.0, count / 10.0), 3)

    def is_mastered(self, skill_name, threshold=0.8, situation="default"):
        """숙달 여부: 최근 성공 이력 존재 여부로 판단.

        threshold 인자는 호환성용. 통계적 임계값으로 쓰지 않음.
        """
        hyps = self.store.find_matching(
            kind="skill",
            predicate=lambda c, n=skill_name, s=situation: (
                c.get("name") == n and c.get("situation") == s
            ),
            status="active",
        )
        if not hyps:
            return False
        return self._has_recent_success(hyps[0].id, limit=5)

    def get_top_skills(self, limit=5):
        """최근 성공 이력이 있는 활성 기술."""
        hyps = self.store.find_matching(
            kind="skill",
            predicate=lambda c: bool(c.get("name")),
            status="active",
        )
        result = []
        for h in hyps:
            count = self._recent_success_count(h.id, limit=10)
            if count == 0:
                continue
            result.append({
                "name": h.content.get("name"),
                "situation": h.content.get("situation"),
                "level": round(min(1.0, count / 10.0), 3),
                "practice": len(self.store.get_predictions(h.id, limit=100)),
            })
        result.sort(key=lambda x: -x["level"])
        return result[:limit]

    def get_weak_skills(self, limit=5):
        """약한 기술: suspect/retired 가설."""
        hyps = self.store.find_hypotheses(kind="skill", status="suspect")
        result = []
        for h in hyps:
            result.append({
                "name": h.content.get("name"),
                "situation": h.content.get("situation"),
                "level": 0.0,
            })
        return result[:limit]

    def auto_practice_from_dialogue(self, query, answer_type, success=True):
        """대화에서 자동으로 기술 연습."""
        skill_map = {
            "qa_answer": "qa_answering",
            "answer": "knowledge_answering",
            "causal": "causal_reasoning",
            "multi_hop": "multi_hop_reasoning",
            "unknown": "handling_unknown",
        }
        skill_name = skill_map.get(answer_type, "general_dialogue")
        if answer_type == "unknown":
            success = False
        return self.practice(skill_name, success=success)

    def correct(self, skill_name, success, situation="default"):
        """사용자 정정."""
        hyps = self.store.find_matching(
            kind="skill",
            predicate=lambda c, n=skill_name, s=situation: (
                c.get("name") == n and c.get("situation") == s
            ),
            status="active",
        )
        if not hyps:
            return {"corrected": False}
        records = self.loop.predict(hyps, {"situation": situation})
        self.loop.observe(
            records,
            {"type": "user_correction", "success": success},
            source="user_correction",
        )
        return {"corrected": True}

    def stats(self):
        hyps = self.store.find_hypotheses(kind="skill")
        return {
            "total_skills": sum(1 for h in hyps if h.status == "active"),
            "total_hypotheses": len(hyps),
            "active": sum(1 for h in hyps if h.status == "active"),
            "suspect": sum(1 for h in hyps if h.status == "suspect"),
            "retired": sum(1 for h in hyps if h.status == "retired"),
            "total_practices": len(self.practice_log),
            "top": self.get_top_skills(limit=3),
            "weak": self.get_weak_skills(limit=3),
        }

    def close(self):
        if self._owns_store:
            self.store.close()