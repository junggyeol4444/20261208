"""Skill evolution — 가설 기반 기술 진화.

기존(통계): avg_level*0.6 + avg_sr*0.4로 조합 평가
신규(가설): "기술 A + B → 조합 기술 C" 가설 → 예측 → 검증 → 수정

가설:
- kind="composite_skill",
  content={"name": C, "components": [A, B], "situation": S}

조합 발견:
- 통계적 level 아님. 두 기술 모두 "최근 성공 이력이 있는 활성 가설"인가.
"""
import time

from .hypothesis import (
    HypothesisStore, LearningLoop, Predictor, Verifier,
    DirectBlameAssigner, Repairer,
)


class CompositePredictor(Predictor):
    """가설 "조합 기술 C가 상황 S에서 유효"를 입력에 적용."""

    def predict(self, hypothesis, input_data):
        situation = input_data.get("situation", "default")
        hyp_situation = hypothesis.content.get("situation", "default")
        if hyp_situation != situation:
            return None
        return {
            "name": hypothesis.content.get("name"),
            "components": hypothesis.content.get("components", []),
            "situation": situation,
            "applies": True,
        }


class CompositeVerifier(Verifier):
    """예측 검증."""

    def verify(self, prediction, observation):
        obs_type = observation.get("type")
        if obs_type in ("practice_result", "user_correction"):
            return {
                "correct": bool(observation.get("success", False)),
                "evidence": {"note": observation.get("note", "")},
            }
        return {"correct": True, "evidence": None}


class CompositeRepairer(Repairer):
    """실패한 가설 수정."""

    def repair(self, culprit, failure_context):
        obs = failure_context.get("observation", {})
        obs_type = obs.get("type")
        actions = []

        if obs_type == "practice_result" and not obs.get("success", False):
            actions.append({
                "action": "suspect",
                "reason": "composite skill failed in this situation",
            })
        elif obs_type == "user_correction":
            if not obs.get("success", False):
                actions.append({
                    "action": "retire",
                    "reason": "user correction: composite skill not useful",
                })

        return actions


class SkillEvolution:
    """가설 기반 기술 진화."""

    def __init__(self, skill_system, hypothesis_store=None, **kwargs):
        self.skill_system = skill_system
        self.store = hypothesis_store or skill_system.store
        self._owns_store = hypothesis_store is None and not hasattr(
            skill_system, "store"
        )
        self.loop = LearningLoop(
            self.store,
            CompositePredictor(),
            CompositeVerifier(),
            DirectBlameAssigner(),
            CompositeRepairer(),
        )
        self.evolution_log = []
        self.discovered_combinations = []

    def _has_recent_success(self, hid, limit=5):
        preds = self.store.get_predictions(hid, limit=limit)
        for p in preds:
            verdicts = self.store.get_verdicts(p["id"])
            if any(v["correct"] for v in verdicts):
                return True
        return False

    def _get_active_skills(self):
        """활성 기술 가설 조회."""
        return self.store.find_matching(
            kind="skill",
            predicate=lambda c: bool(c.get("name")),
            status="active",
        )

    def discover_combinations(self, min_level=0.5):
        """조합 가능한 기술 쌍 발견.

        min_level 인자는 호환성용. 통계로는 쓰지 않음.
        구조적 기준: 두 기술 모두 최근 성공 이력이 있는 활성 가설.
        """
        active = self._get_active_skills()
        mastered = [
            h for h in active
            if self._has_recent_success(h.id, limit=5)
        ]
        if len(mastered) < 2:
            return []

        combinations = []
        for i in range(len(mastered)):
            for j in range(i + 1, len(mastered)):
                a = mastered[i].content.get("name")
                b = mastered[j].content.get("name")
                if not a or not b or a == b:
                    continue
                combo_name = f"{a}+{b}"
                existing = self.store.find_matching(
                    kind="composite_skill",
                    predicate=lambda c, n=combo_name: c.get("name") == n,
                    status=None,
                )
                if existing:
                    continue
                combinations.append({
                    "name": combo_name,
                    "components": [a, b],
                    "reason": "두 기술 모두 최근 성공 이력 있음",
                })

        self.discovered_combinations.extend(combinations)
        return combinations[:10]

    def register_composite(self, name, components, description=None,
                           situation="default"):
        """조합 기술 등록."""
        existing = self.store.find_matching(
            kind="composite_skill",
            predicate=lambda c, n=name: c.get("name") == n,
            status=None,
        )
        if existing:
            return {
                "registered": False,
                "reason": "이미 존재",
                "skill": {
                    "name": name,
                    "components": existing[0].content.get("components", []),
                },
            }

        for c in components:
            found = self.store.find_matching(
                kind="skill",
                predicate=lambda x, n=c: x.get("name") == n,
                status=None,
            )
            if not found:
                return {
                    "registered": False,
                    "reason": f"하위 기술 '{c}' 없음",
                }

        hyp = self.store.add_hypothesis(
            kind="composite_skill",
            content={
                "name": name,
                "components": list(components),
                "situation": situation,
                "description": description,
            },
            created_from={"source": "registration"},
        )
        return {
            "registered": True,
            "skill": {
                "name": name,
                "components": list(components),
                "hypothesis_id": hyp.id,
            },
        }

    def practice_composite(self, name, success=True, situation="default"):
        """조합 기술 연습."""
        hyps = self.store.find_matching(
            kind="composite_skill",
            predicate=lambda c, n=name: c.get("name") == n,
            status="active",
        )
        if not hyps:
            return {"practiced": False, "reason": "조합 기술 없음"}

        records = self.loop.predict(hyps, {"situation": situation})
        self.loop.observe(
            records,
            {
                "type": "practice_result",
                "success": success,
                "note": f"composite={name}",
            },
            source="prediction_observation",
        )

        for c in hyps[0].content.get("components", []):
            self.skill_system.practice(c, success=success, situation=situation)

        return {
            "practiced": True,
            "name": name,
            "success": success,
        }

    def auto_evolve(self, min_level=0.5, max_new=3):
        """자동으로 새 조합 기술 생성.

        min_level 인자는 호환성용. 통계로는 쓰지 않음.
        """
        combinations = self.discover_combinations(min_level=min_level)
        registered = []
        for combo in combinations[:max_new]:
            r = self.register_composite(
                combo["name"],
                combo["components"],
                description=f"자동 생성: {combo['reason']}",
            )
            if r["registered"]:
                registered.append(r)

        result = {
            "timestamp": int(time.time()),
            "discovered": len(combinations),
            "registered": len(registered),
            "details": registered,
        }
        self.evolution_log.append(result)
        return result

    def get_skill_hierarchy(self):
        """기술 계층 구조."""
        active_skills = self.store.find_matching(
            kind="skill",
            predicate=lambda c: bool(c.get("name")),
            status="active",
        )
        composite_hyps = self.store.find_matching(
            kind="composite_skill",
            predicate=lambda c: bool(c.get("name")),
            status="active",
        )

        used_in_composite = set()
        for h in composite_hyps:
            used_in_composite.update(h.content.get("components", []))

        base_skills = []
        for h in active_skills:
            name = h.content.get("name")
            base_skills.append({
                "name": name,
                "situation": h.content.get("situation"),
                "used_in_composite": name in used_in_composite,
            })

        composite_skills = []
        for h in composite_hyps:
            composite_skills.append({
                "name": h.content.get("name"),
                "components": h.content.get("components", []),
                "situation": h.content.get("situation"),
                "hypothesis_id": h.id,
            })

        return {
            "base_skills": base_skills,
            "composite_skills": composite_skills,
        }

    def get_top_composites(self, limit=5):
        """최근 성공 이력이 있는 조합 기술."""
        hyps = self.store.find_matching(
            kind="composite_skill",
            predicate=lambda c: bool(c.get("name")),
            status="active",
        )
        result = []
        for h in hyps:
            if not self._has_recent_success(h.id, limit=5):
                continue
            result.append({
                "name": h.content.get("name"),
                "components": h.content.get("components", []),
                "situation": h.content.get("situation"),
            })
        return result[:limit]

    def get_weak_composites(self, limit=5):
        """약한 조합 기술: suspect 가설."""
        hyps = self.store.find_hypotheses(
            kind="composite_skill", status="suspect"
        )
        result = []
        for h in hyps:
            result.append({
                "name": h.content.get("name"),
                "components": h.content.get("components", []),
                "situation": h.content.get("situation"),
            })
        return result[:limit]

    def get_composite(self, name):
        hyps = self.store.find_matching(
            kind="composite_skill",
            predicate=lambda c, n=name: c.get("name") == n,
            status="active",
        )
        if not hyps:
            return None
        h = hyps[0]
        return {
            "name": h.content.get("name"),
            "components": h.content.get("components", []),
            "situation": h.content.get("situation"),
            "hypothesis_id": h.id,
        }

    def get_components(self, name):
        hyps = self.store.find_matching(
            kind="composite_skill",
            predicate=lambda c, n=name: c.get("name") == n,
            status="active",
        )
        if not hyps:
            return []
        return list(hyps[0].content.get("components", []))

    def correct(self, name, success, situation="default"):
        """사용자 정정."""
        hyps = self.store.find_matching(
            kind="composite_skill",
            predicate=lambda c, n=name: c.get("name") == n,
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
        hyps = self.store.find_hypotheses(kind="composite_skill")
        return {
            "total_composites": sum(1 for h in hyps if h.status == "active"),
            "total_hypotheses": len(hyps),
            "active": sum(1 for h in hyps if h.status == "active"),
            "suspect": sum(1 for h in hyps if h.status == "suspect"),
            "retired": sum(1 for h in hyps if h.status == "retired"),
            "total_combinations_discovered": len(self.discovered_combinations),
            "evolution_cycles": len(self.evolution_log),
            "top_composites": self.get_top_composites(limit=3),
            "recent": self.evolution_log[-1] if self.evolution_log else None,
        }

    def close(self):
        if self._owns_store:
            self.store.close()