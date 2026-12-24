"""Goal evolution — 가설 기반 목표 진화.

기존(통계): 성공률 임계값으로 우선순위 조정, 오래된 목표 자동 포기
신규(가설): "이 목표는 가치 있다" 가설 → 예측 → 검증 → 수정

가설:
- kind="goal", content={"description": ..., "parent": ..., "source": ...}

우선순위:
- 통계적 성공률 아님. "구조적 관련성"으로만:
  - 부모 목표가 활성인가
  - 현재 호기심 공백과 관련 있는가
  - 최근 대화 주제와 관련 있는가

은퇴:
- 완료 → retire (완료 사유)
- 포기 → retire (포기 사유)
- 반복 실패 → retire (모든 최근 예측 실패)
"""
import time

from .hypothesis import (
    HypothesisStore, LearningLoop, Predictor, Verifier,
    DirectBlameAssigner, Repairer,
)


class GoalPredictor(Predictor):
    """가설 "이 목표는 가치 있다"를 입력에 적용."""

    def predict(self, hypothesis, input_data):
        description = hypothesis.content.get("description")
        if not description:
            return None
        return {
            "description": description,
            "will_succeed": True,
            "applies": True,
        }


class GoalVerifier(Verifier):
    """예측 검증."""

    def verify(self, prediction, observation):
        obs_type = observation.get("type")
        if obs_type in ("attempt_result", "user_correction"):
            return {
                "correct": bool(observation.get("success", False)),
                "evidence": {"note": observation.get("note", "")},
            }
        return {"correct": True, "evidence": None}


class GoalRepairer(Repairer):
    """실패한 가설 수정."""

    def repair(self, culprit, failure_context):
        obs = failure_context.get("observation", {})
        obs_type = obs.get("type")
        actions = []

        if obs_type == "attempt_result" and not obs.get("success", False):
            actions.append({
                "action": "suspect",
                "reason": "goal attempt failed",
            })
        elif obs_type == "user_correction":
            if not obs.get("success", False):
                actions.append({
                    "action": "retire",
                    "reason": "user abandoned goal",
                })

        return actions


class GoalEvolution:
    """가설 기반 목표 진화."""

    def __init__(self, jarvis_ref, hypothesis_store=None, **kwargs):
        self.jarvis = jarvis_ref
        self.store = hypothesis_store or HypothesisStore("hypotheses.db")
        self._owns_store = hypothesis_store is None
        self.loop = LearningLoop(
            self.store,
            GoalPredictor(),
            GoalVerifier(),
            DirectBlameAssigner(),
            GoalRepairer(),
        )
        self.evolution_log = []
        self.abandoned_goals = []

    # ============================================================
    # 1. 목표 생성
    # ============================================================

    def _create_goal(self, description, priority=0.5, parent=None,
                     source="manual"):
        """목표 생성 (가설로)."""
        existing = self.store.find_matching(
            kind="goal",
            predicate=lambda c, d=description: c.get("description") == d,
            status=None,
        )
        if existing:
            return existing[0]

        hyp = self.store.add_hypothesis(
            kind="goal",
            content={
                "description": description,
                "parent": parent,
                "source": source,
                "priority_hint": priority,
            },
            created_from={"source": source},
        )
        return hyp

    def generate_from_curiosity(self, max_goals=3):
        generated = []
        try:
            gaps = self.jarvis.curiosity.find_gaps(limit=max_goals * 2)
            for gap in gaps[:max_goals]:
                question = gap.get("question", "")
                if not question:
                    continue
                existing = self.store.find_matching(
                    kind="goal",
                    predicate=lambda c, q=question: c.get("description") == q,
                    status=None,
                )
                if existing:
                    continue
                hyp = self._create_goal(
                    description=question,
                    priority=gap.get("priority", 0.5),
                    source="curiosity",
                )
                generated.append(self._to_goal_dict(hyp))
        except Exception:
            pass
        return {
            "generated": len(generated),
            "goals": generated,
            "timestamp": int(time.time()),
        }

    def generate_from_dialogue(self, max_goals=2):
        generated = []
        try:
            history = self.jarvis.chat_history
            if len(history) < 5:
                return {"generated": 0, "goals": []}
            recent = history[-20:]
            unknown_queries = []
            for q, a in recent:
                if isinstance(a, dict) and a.get("type") == "unknown":
                    unknown_queries.append(q)
            for q in unknown_queries[:max_goals]:
                desc = f"'{q[:40]}'에 대해 배우기"
                existing = self.store.find_matching(
                    kind="goal",
                    predicate=lambda c, d=desc: c.get("description") == d,
                    status=None,
                )
                if existing:
                    continue
                hyp = self._create_goal(
                    description=desc,
                    priority=0.7,
                    source="dialogue",
                )
                generated.append(self._to_goal_dict(hyp))
        except Exception:
            pass
        return {
            "generated": len(generated),
            "goals": generated,
            "timestamp": int(time.time()),
        }

    def generate_from_reflection(self, max_goals=2):
        generated = []
        try:
            reflections = self.jarvis.reflection_loop.reflections
            if not reflections:
                return {"generated": 0, "goals": []}
            last = reflections[-1]
            dialogue = last.get("dialogue", {}).get("dialogue", [])
            for d in dialogue[:max_goals]:
                question = d.get("question", "")
                answer = d.get("answer", "")
                if not question:
                    continue
                if len(answer) < 20:
                    desc = f"성찰: {question[:40]}"
                    existing = self.store.find_matching(
                        kind="goal",
                        predicate=lambda c, d2=desc: c.get("description") == d2,
                        status=None,
                    )
                    if existing:
                        continue
                    hyp = self._create_goal(
                        description=desc,
                        priority=0.6,
                        source="reflection",
                    )
                    generated.append(self._to_goal_dict(hyp))
        except Exception:
            pass
        return {
            "generated": len(generated),
            "goals": generated,
            "timestamp": int(time.time()),
        }

    # ============================================================
    # 2. 구조적 관련성 (통계 아님)
    # ============================================================

    def _get_current_context(self):
        context = {"curiosity_gaps": [], "recent_topics": []}
        try:
            gaps = self.jarvis.curiosity.find_gaps(limit=5)
            for g in gaps:
                concept = g.get("concept") or g.get("subject") or ""
                if concept:
                    context["curiosity_gaps"].append(concept)
        except Exception:
            pass
        try:
            episodes = self.jarvis.episodic.recall_recent(limit=5)
            for ep in episodes:
                user_text = ep.get("user_text", "")
                for w in user_text.split()[:3]:
                    if len(w) >= 2:
                        context["recent_topics"].append(w)
        except Exception:
            pass
        return context

    def _compute_relevance(self, hyp, context):
        """구조적 관련성 (통계 아님)."""
        score = 0.0
        parent_id = hyp.content.get("parent")
        if parent_id:
            parent = self.store.get_hypothesis(parent_id)
            if parent and parent.status == "active":
                score += 0.3
        description = hyp.content.get("description", "")
        for gap in context.get("curiosity_gaps", []):
            if gap and gap in description:
                score += 0.4
                break
        for topic in context.get("recent_topics", []):
            if topic and topic in description:
                score += 0.3
                break
        return round(min(1.0, score), 3)

    # ============================================================
    # 3. 시도 기록 / 진화
    # ============================================================

    def record_attempt(self, goal_id, success):
        """목표 시도 결과 기록 → 가설 검증."""
        hyp = self.store.get_hypothesis(goal_id)
        if not hyp or hyp.kind != "goal":
            return {"recorded": False, "reason": "목표 없음"}

        records = self.loop.predict([hyp], {"goal_id": goal_id})
        self.loop.observe(
            records,
            {
                "type": "attempt_result",
                "success": success,
                "note": f"goal_id={goal_id}",
            },
            source="prediction_observation",
        )
        return {
            "recorded": True,
            "goal": self._to_goal_dict(self.store.get_hypothesis(goal_id)),
        }

    def _all_recent_failed(self, hid, limit=5):
        preds = self.store.get_predictions(hid, limit=limit)
        if not preds:
            return False
        for p in preds:
            verdicts = self.store.get_verdicts(p["id"])
            if any(v["correct"] for v in verdicts):
                return False
        return True

    def evolve_priorities(self):
        """우선순위 재조정.

        통계적 성공률 아님.
        suspect 가설 중 최근 예측이 모두 실패면 retire.
        """
        suspect = self.store.find_hypotheses(kind="goal", status="suspect")
        retired = 0
        for h in suspect:
            if self._all_recent_failed(h.id):
                self.store.update_status(h.id, "retired")
                self.store.record_repair(
                    h.id, "retire", h.content, None,
                    "all recent attempts failed",
                )
                retired += 1
        result = {
            "retired": retired,
            "timestamp": int(time.time()),
        }
        self.evolution_log.append(result)
        return result

    # ============================================================
    # 4. 은퇴
    # ============================================================

    def complete_goal(self, goal_id):
        hyp = self.store.get_hypothesis(goal_id)
        if not hyp or hyp.kind != "goal":
            return {"completed": False, "reason": "목표 없음"}
        self.store.update_status(goal_id, "retired")
        self.store.record_repair(
            goal_id, "retire", hyp.content, None, "completed",
        )
        return {
            "completed": True,
            "goal": self._to_goal_dict(self.store.get_hypothesis(goal_id)),
        }

    def abandon_goal(self, goal_id, reason="too_hard"):
        hyp = self.store.get_hypothesis(goal_id)
        if not hyp or hyp.kind != "goal":
            return {"abandoned": False, "reason": "목표 없음"}
        self.store.update_status(goal_id, "retired")
        self.store.record_repair(
            goal_id, "retire", hyp.content, None, f"abandoned: {reason}",
        )
        self.abandoned_goals.append({
            "goal_id": goal_id,
            "description": hyp.content.get("description"),
            "reason": reason,
            "timestamp": int(time.time()),
        })
        return {
            "abandoned": True,
            "goal": self._to_goal_dict(self.store.get_hypothesis(goal_id)),
        }

    def auto_abandon_stale(self, max_attempts=5, min_success_rate=0.2):
        """오래된 목표 자동 포기.

        max_attempts, min_success_rate 인자는 호환성용. 통계로는 쓰지 않음.
        구조적 기준: suspect 가설 중 최근 예측이 모두 실패.
        """
        suspect = self.store.find_hypotheses(kind="goal", status="suspect")
        abandoned = 0
        for h in suspect:
            if self._all_recent_failed(h.id):
                self.abandon_goal(h.id, reason="repeated_failure")
                abandoned += 1
        return {"abandoned": abandoned}

    # ============================================================
    # 5. 계층
    # ============================================================

    def create_subgoal(self, parent_id, description, priority=0.5):
        parent = self.store.get_hypothesis(parent_id)
        if not parent or parent.kind != "goal":
            return {"created": False, "reason": "부모 목표 없음"}
        hyp = self._create_goal(
            description=description,
            priority=priority,
            parent=parent_id,
            source="subgoal",
        )
        return {
            "created": True,
            "subgoal": self._to_goal_dict(hyp),
        }

    def get_goal_tree(self, root_id):
        root = self.store.get_hypothesis(root_id)
        if not root or root.kind != "goal":
            return None

        def build(goal_id):
            hyp = self.store.get_hypothesis(goal_id)
            if not hyp:
                return None
            children = []
            all_goals = self.store.find_hypotheses(kind="goal")
            for g in all_goals:
                if g.content.get("parent") == goal_id:
                    child = build(g.id)
                    if child:
                        children.append(child)
            return {
                "goal": self._to_goal_dict(hyp),
                "children": children,
            }

        return build(root_id)

    # ============================================================
    # 6. 조회
    # ============================================================

    def _to_goal_dict(self, hyp, relevance=None):
        if not hyp:
            return None
        return {
            "id": hyp.id,
            "description": hyp.content.get("description"),
            "parent": hyp.content.get("parent"),
            "source": hyp.content.get("source"),
            "status": hyp.status,
            "relevance": relevance,
            "created_at": hyp.created_at,
            "updated_at": hyp.updated_at,
        }

    def get_pending_goals(self, limit=10):
        """대기 중 목표: 활성 가설을 관련성 순으로."""
        hyps = self.store.find_matching(
            kind="goal",
            predicate=lambda c: bool(c.get("description")),
            status="active",
        )
        context = self._get_current_context()
        scored = []
        for h in hyps:
            relevance = self._compute_relevance(h, context)
            scored.append((relevance, h))
        scored.sort(key=lambda x: -x[0])
        return [
            self._to_goal_dict(h, relevance=rel)
            for rel, h in scored[:limit]
        ]

    def get_completed_goals(self, limit=10):
        hyps = self.store.find_hypotheses(kind="goal", status="retired")
        result = []
        for h in hyps:
            repairs = self.store.get_repairs(h.id, limit=1)
            if repairs and repairs[0].get("reason") == "completed":
                result.append(self._to_goal_dict(h))
        result.sort(key=lambda x: -(x.get("updated_at") or 0))
        return result[:limit]

    def get_goal_by_id(self, goal_id):
        hyp = self.store.get_hypothesis(goal_id)
        if not hyp or hyp.kind != "goal":
            return None
        return self._to_goal_dict(hyp)

    def correct(self, goal_id, success):
        """사용자 정정: 이 목표는 성공/실패했다."""
        hyp = self.store.get_hypothesis(goal_id)
        if not hyp or hyp.kind != "goal":
            return {"corrected": False}
        records = self.loop.predict([hyp], {"goal_id": goal_id})
        self.loop.observe(
            records,
            {"type": "user_correction", "success": success},
            source="user_correction",
        )
        return {"corrected": True}

    # ============================================================
    # 7. 자동 진화
    # ============================================================

    def auto_evolve(self):
        results = {}
        results["from_curiosity"] = self.generate_from_curiosity(max_goals=2)
        results["from_dialogue"] = self.generate_from_dialogue(max_goals=1)
        results["from_reflection"] = self.generate_from_reflection(max_goals=1)
        results["priorities"] = self.evolve_priorities()
        results["abandoned"] = self.auto_abandon_stale()

        summary = {
            "timestamp": int(time.time()),
            "new_goals": (
                results["from_curiosity"]["generated"]
                + results["from_dialogue"]["generated"]
                + results["from_reflection"]["generated"]
            ),
            "priorities_evolved": results["priorities"]["retired"],
            "abandoned": results["abandoned"]["abandoned"],
            "details": results,
        }
        self.evolution_log.append(summary)
        return summary

    def stats(self):
        hyps = self.store.find_hypotheses(kind="goal")
        return {
            "total_goals": len(hyps),
            "pending": sum(1 for h in hyps if h.status == "active"),
            "suspect": sum(1 for h in hyps if h.status == "suspect"),
            "completed": sum(
                1 for h in hyps if h.status == "retired"
                and self.store.get_repairs(h.id, limit=1)
                and self.store.get_repairs(h.id, limit=1)[0].get("reason") == "completed"
            ),
            "abandoned": sum(
                1 for h in hyps if h.status == "retired"
                and self.store.get_repairs(h.id, limit=1)
                and "abandoned" in (self.store.get_repairs(h.id, limit=1)[0].get("reason") or "")
            ),
            "evolution_cycles": len(self.evolution_log),
            "recent": self.evolution_log[-1] if self.evolution_log else None,
        }

    def close(self):
        if self._owns_store:
            self.store.close()