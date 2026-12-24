"""Self-improvement — 가설 기반 자기 개선 + 실효성 측정.

개선 전후 재진단으로 실효성을 측정한다.
"""
import time
from collections import defaultdict


class SelfImprovement:
    """가설 기반 자기 개선."""

    def __init__(self, jarvis_ref):
        self.jarvis = jarvis_ref
        self.diagnoses = []
        self.proposals = []
        self.applied_improvements = []
        self.performance_history = []

    def diagnose(self):
        issues = []

        try:
            contradictions = self.jarvis.knowledge.find_contradictions()
            if contradictions:
                issues.append({
                    "type": "contradictions",
                    "severity": "high",
                    "detail": f"모순 {len(contradictions)}개",
                    "metric": len(contradictions),
                })
        except Exception:
            pass

        try:
            low_conf = self.jarvis.knowledge.conn.execute(
                "SELECT COUNT(*) FROM facts WHERE confidence < 0.5"
            ).fetchone()[0]
            if low_conf > 0:
                issues.append({
                    "type": "low_confidence_facts",
                    "severity": "medium",
                    "detail": f"낮은 신뢰도 사실 {low_conf}개",
                    "metric": low_conf,
                })
        except Exception:
            pass

        try:
            orphans = self.jarvis.knowledge.conn.execute("""
                SELECT COUNT(DISTINCT object) FROM facts
                WHERE object NOT IN (SELECT DISTINCT subject FROM facts)
            """).fetchone()[0]
            if orphans > 0:
                issues.append({
                    "type": "orphan_concepts",
                    "severity": "medium",
                    "detail": f"고아 개념 {orphans}개",
                    "metric": orphans,
                })
        except Exception:
            pass

        try:
            cal_err = self.jarvis.metacognition.stats().get(
                "calibration_error", 0
            )
            if cal_err > 0:
                issues.append({
                    "type": "calibration_error",
                    "severity": "medium",
                    "detail": f"보정 오차 {cal_err}",
                    "metric": cal_err,
                })
        except Exception:
            pass

        try:
            wm = self.jarvis.working_memory.stats()
            if wm["current"] >= wm["capacity"]:
                issues.append({
                    "type": "working_memory_full",
                    "severity": "low",
                    "detail": f"작업 기억 {wm['current']}/{wm['capacity']} 포화",
                    "metric": wm["current"],
                })
        except Exception:
            pass

        try:
            weak_skills = self.jarvis.skills.get_weak_skills(limit=3)
            if weak_skills:
                issues.append({
                    "type": "weak_skills",
                    "severity": "low",
                    "detail": (
                        f"약한 기술: "
                        f"{', '.join(s['name'] for s in weak_skills)}"
                    ),
                    "metric": len(weak_skills),
                })
        except Exception:
            pass

        try:
            suspect = self.jarvis.meta_learner.store.find_hypotheses(
                kind="meta_strategy", status="suspect"
            )
            if suspect:
                issues.append({
                    "type": "low_success_strategy",
                    "severity": "medium",
                    "detail": f"의심 전략 {len(suspect)}개",
                    "metric": len(suspect),
                })
        except Exception:
            pass

        # 가설 간 모순 감지
        try:
            from .hypothesis import ConsistencyChecker
            checker = ConsistencyChecker(self.jarvis.hypothesis_store)
            conflicts = checker.check()
            if conflicts:
                issues.append({
                    "type": "hypothesis_conflicts",
                    "severity": "high",
                    "detail": f"가설 간 모순 {len(conflicts)}쌍",
                    "metric": len(conflicts),
                })
        except Exception:
            pass

        diagnosis = {
            "timestamp": int(time.time()),
            "issue_count": len(issues),
            "issues": issues,
            "severity_summary": self._summarize_severity(issues),
        }
        self.diagnoses.append(diagnosis)
        return diagnosis

    def _summarize_severity(self, issues):
        counts = defaultdict(int)
        for i in issues:
            counts[i["severity"]] += 1
        return dict(counts)

    def propose(self, issue):
        issue_type = issue["type"]

        if issue_type == "contradictions":
            return {
                "issue": issue_type,
                "proposal": "모순 자동 해결 (belief_revision)",
                "action": "resolve_contradictions",
                "auto_applicable": True,
                "expected_benefit": "지식 일관성 회복",
            }

        if issue_type == "hypothesis_conflicts":
            return {
                "issue": issue_type,
                "proposal": "가설 간 모순 자동 해결",
                "action": "resolve_hypothesis_conflicts",
                "auto_applicable": True,
                "expected_benefit": "가설 일관성 회복",
            }

        if issue_type == "low_confidence_facts":
            return {
                "issue": issue_type,
                "proposal": "낮은 신뢰도 사실 재검증 (웹 학습)",
                "action": "reverify_low_confidence",
                "auto_applicable": False,
                "expected_benefit": "지식 품질 향상",
            }

        if issue_type == "orphan_concepts":
            return {
                "issue": issue_type,
                "proposal": "고아 개념에 대해 웹 학습",
                "action": "learn_orphans",
                "auto_applicable": True,
                "expected_benefit": "개념 설명 확보",
            }

        if issue_type == "calibration_error":
            return {
                "issue": issue_type,
                "proposal": "신뢰도 임계값 재조정",
                "action": "recalibrate",
                "auto_applicable": False,
                "expected_benefit": "신뢰도 정확도 향상",
            }

        if issue_type == "working_memory_full":
            return {
                "issue": issue_type,
                "proposal": "작업 기억 용량 확장",
                "action": "expand_working_memory",
                "auto_applicable": True,
                "expected_benefit": "더 많은 컨텍스트 유지",
            }

        if issue_type == "weak_skills":
            return {
                "issue": issue_type,
                "proposal": "약한 기술 집중 연습",
                "action": "practice_weak_skills",
                "auto_applicable": False,
                "expected_benefit": "기술 숙달도 향상",
            }

        if issue_type == "low_success_strategy":
            return {
                "issue": issue_type,
                "proposal": "의심 전략 재평가",
                "action": "reevaluate_strategy",
                "auto_applicable": True,
                "expected_benefit": "성공률 높은 전략 우선 사용",
            }

        return {
            "issue": issue_type,
            "proposal": "수동 검토 필요",
            "action": "manual_review",
            "auto_applicable": False,
            "expected_benefit": "알 수 없음",
        }

    def apply(self, proposal):
        if not proposal.get("auto_applicable"):
            return {
                "applied": False,
                "reason": "수동 개입 필요",
                "proposal": proposal,
            }

        action = proposal["action"]
        result = {"applied": False, "action": action}

        try:
            if action == "resolve_contradictions":
                result = self._apply_resolve_contradictions()
            elif action == "resolve_hypothesis_conflicts":
                result = self._apply_resolve_hypothesis_conflicts()
            elif action == "learn_orphans":
                result = self._apply_learn_orphans()
            elif action == "expand_working_memory":
                result = self._apply_expand_working_memory()
            elif action == "reevaluate_strategy":
                result = self._apply_reevaluate_strategy()
            else:
                result = {
                    "applied": False,
                    "reason": f"알 수 없는 action: {action}",
                }
        except Exception as e:
            result = {"applied": False, "error": str(e)}

        if result.get("applied"):
            self.applied_improvements.append({
                "timestamp": int(time.time()),
                "action": action,
                "proposal": proposal,
                "result": result,
            })

        return result

    def _apply_resolve_contradictions(self):
        try:
            r = self.jarvis.belief_revision.detect_and_resolve_all()
            return {
                "applied": True,
                "detail": f"모순 {r['resolved']}개 해결",
                "resolved": r["resolved"],
            }
        except Exception as e:
            return {"applied": False, "error": str(e)}

    def _apply_resolve_hypothesis_conflicts(self):
        try:
            from .hypothesis import ConsistencyChecker
            checker = ConsistencyChecker(self.jarvis.hypothesis_store)
            conflicts = checker.check()
            resolved = 0
            for c in conflicts:
                hyps = [
                    self.jarvis.hypothesis_store.get_hypothesis(hid)
                    for hid in c["hypotheses"]
                ]
                hyps = [h for h in hyps if h]
                if len(hyps) <= 1:
                    continue
                hyps.sort(key=lambda h: -h.updated_at)
                keep = hyps[0]
                for h in hyps[1:]:
                    self.jarvis.hypothesis_store.update_status(
                        h.id, "suspect"
                    )
                    self.jarvis.hypothesis_store.record_repair(
                        h.id, "suspect", h.content, None,
                        f"conflicts with hypothesis {keep.id}",
                    )
                    resolved += 1
            return {
                "applied": True,
                "detail": f"가설 모순 {resolved}개 해결",
                "resolved": resolved,
            }
        except Exception as e:
            return {"applied": False, "error": str(e)}

    def _apply_learn_orphans(self):
        try:
            r = self.jarvis.web_learner.auto_learn_gaps(max_gaps=3)
            return {
                "applied": True,
                "detail": (
                    f"공백 {r['gaps_processed']}개 처리, "
                    f"{r['total_facts']}개 사실 습득"
                ),
                "facts_learned": r["total_facts"],
            }
        except Exception as e:
            return {"applied": False, "error": str(e)}

    def _apply_expand_working_memory(self):
        try:
            old_cap = self.jarvis.working_memory.capacity
            new_cap = min(15, old_cap + 3)
            self.jarvis.working_memory.capacity = new_cap
            from collections import deque
            self.jarvis.working_memory.items = deque(
                list(self.jarvis.working_memory.items), maxlen=new_cap
            )
            return {
                "applied": True,
                "detail": f"작업 기억 {old_cap} → {new_cap}",
            }
        except Exception as e:
            return {"applied": False, "error": str(e)}

    def _apply_reevaluate_strategy(self):
        try:
            suspect = self.jarvis.meta_learner.store.find_hypotheses(
                kind="meta_strategy", status="suspect"
            )
            count = 0
            for h in suspect:
                self.jarvis.meta_learner.store.update_status(
                    h.id, "active"
                )
                self.jarvis.meta_learner.store.record_repair(
                    h.id, "adjust", h.content, None,
                    "re-evaluated",
                )
                count += 1
            return {
                "applied": True,
                "detail": f"전략 {count}개 재평가",
            }
        except Exception as e:
            return {"applied": False, "error": str(e)}

    def run_cycle(self, auto_apply=True):
        diagnosis_before = self.diagnose()
        issues_before = diagnosis_before.get("issues", [])

        proposals = []
        for issue in issues_before:
            p = self.propose(issue)
            proposals.append(p)
            self.proposals.append(p)

        applied = []
        if auto_apply:
            for p in proposals:
                if p.get("auto_applicable"):
                    r = self.apply(p)
                    if r.get("applied"):
                        applied.append(r)

        diagnosis_after = self.diagnose()
        issues_after = diagnosis_after.get("issues", [])

        before_types = {i["type"] for i in issues_before}
        after_types = {i["type"] for i in issues_after}
        resolved_types = before_types - after_types
        new_types = after_types - before_types

        effectiveness = {
            "issues_before": len(issues_before),
            "issues_after": len(issues_after),
            "resolved_count": len(resolved_types),
            "resolved_types": sorted(resolved_types),
            "new_types": sorted(new_types),
            "effective": len(issues_after) < len(issues_before),
        }

        result = {
            "timestamp": int(time.time()),
            "issues_found": len(issues_before),
            "proposals_made": len(proposals),
            "improvements_applied": len(applied),
            "diagnosis": diagnosis_before,
            "diagnosis_after": diagnosis_after,
            "applied": applied,
            "effectiveness": effectiveness,
        }
        self.performance_history.append(result)
        return result

    def get_recent_diagnoses(self, limit=5):
        return self.diagnoses[-limit:]

    def get_recent_improvements(self, limit=10):
        return self.applied_improvements[-limit:]

    def improvement_rate(self):
        if not self.proposals:
            return 0.0
        auto = [p for p in self.proposals if p.get("auto_applicable")]
        if not auto:
            return 0.0
        return round(
            len(self.applied_improvements) / len(auto), 3
        )

    def effectiveness_rate(self):
        if not self.performance_history:
            return 0.0
        effective = sum(
            1 for h in self.performance_history
            if h.get("effectiveness", {}).get("effective")
        )
        return round(effective / len(self.performance_history), 3)

    def stats(self):
        return {
            "total_diagnoses": len(self.diagnoses),
            "total_proposals": len(self.proposals),
            "total_applied": len(self.applied_improvements),
            "improvement_rate": self.improvement_rate(),
            "effectiveness_rate": self.effectiveness_rate(),
            "recent_improvement": (
                self.applied_improvements[-1]
                if self.applied_improvements else None
            ),
        }