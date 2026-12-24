"""Learning scheduler — 이벤트 기반 학습 스케줄러.

수정 사항:
- 신규 이벤트 추가: curiosity_learned, experiment_confirmed
- 이벤트별 학습 실행 로직 확장
"""
from collections import deque
import time


class LearningScheduler:
    """이벤트 기반 학습 스케줄러."""

    ANSWER_FAILURE_THRESHOLD = 3
    UNKNOWN_THRESHOLD = 2
    LOW_ACCURACY_MIN_SAMPLES = 5
    THROTTLE_SEC = 30

    def __init__(self, jarvis_ref):
        self.jarvis = jarvis_ref
        self.event_log = []
        self.answer_failures = deque(maxlen=10)
        self.unknown_queries = deque(maxlen=10)
        self.last_triggered = {}

    # ============================================================
    # 이벤트 수신
    # ============================================================

    def on_answer_failure(self, query, answer_type, verification):
        self.answer_failures.append({
            "query": query,
            "answer_type": answer_type,
            "verification": verification,
            "timestamp": int(time.time()),
        })
        self._check_answer_failure()

    def on_unknown(self, query):
        self.unknown_queries.append({
            "query": query,
            "timestamp": int(time.time()),
        })
        self._check_unknown()

    # ============================================================
    # 트리거 확인
    # ============================================================

    def _check_answer_failure(self):
        if len(self.answer_failures) < self.ANSWER_FAILURE_THRESHOLD:
            return
        recent = list(self.answer_failures)[-self.ANSWER_FAILURE_THRESHOLD:]
        if not all(
            not f["verification"].get("correct", True) for f in recent
        ):
            return
        types = {f["answer_type"] for f in recent}
        if len(types) != 1:
            return
        answer_type = list(types)[0]
        self._trigger(
            "consecutive_failure",
            {"answer_type": answer_type, "count": len(recent)},
        )

    def _check_unknown(self):
        if len(self.unknown_queries) < self.UNKNOWN_THRESHOLD:
            return
        recent = list(self.unknown_queries)[-self.UNKNOWN_THRESHOLD:]
        now = int(time.time())
        if now - recent[0]["timestamp"] < 60:
            self._trigger(
                "consecutive_unknown",
                {"queries": [q["query"] for q in recent]},
            )

    # ============================================================
    # 트리거 실행
    # ============================================================

    def _trigger(self, event_type, details):
        now = int(time.time())
        last = self.last_triggered.get(event_type, 0)
        if now - last < self.THROTTLE_SEC:
            return
        self.last_triggered[event_type] = now

        result = self._run_learning(event_type, details)
        self.event_log.append({
            "event_type": event_type,
            "details": details,
            "result": result,
            "timestamp": now,
        })

    def _run_learning(self, event_type, details):
        if event_type == "consecutive_failure":
            return self._learn_from_failure(details)
        if event_type == "consecutive_unknown":
            return self._learn_from_unknown(details)
        if event_type == "knowledge_gap":
            return self._learn_from_gap(details)
        if event_type == "contradiction":
            return self._resolve_contradiction(details)
        if event_type == "low_accuracy_type":
            return self._learn_from_failure(details)
        if event_type == "curiosity_learned":
            return self._learn_from_curiosity(details)
        if event_type == "experiment_confirmed":
            return self._learn_from_experiment(details)
        return {"action": "none"}

    def _learn_from_failure(self, details):
        answer_type = details.get("answer_type")
        if answer_type in ("answer", "causal", "qa_answer", "deep_qa"):
            try:
                r = self.jarvis.web_learner.auto_learn_gaps(max_gaps=2)
                return {
                    "action": "web_learn",
                    "facts": r.get("total_facts", 0),
                }
            except Exception as e:
                return {"action": "error", "error": str(e)}
        try:
            r = self.jarvis.concept_former.form_all(limit=5)
            return {
                "action": "concept_former",
                "formed": r.get("formed", 0),
            }
        except Exception as e:
            return {"action": "error", "error": str(e)}

    def _learn_from_unknown(self, details):
        queries = details.get("queries", [])
        if not queries:
            return {"action": "none"}
        query = queries[-1]
        try:
            r = self.jarvis.web_learner.learn_from_query(
                query, max_sources=2
            )
            return {
                "action": "web_learn",
                "query": query,
                "facts": r.get("facts", 0),
            }
        except Exception as e:
            return {"action": "error", "error": str(e)}

    def _learn_from_gap(self, details):
        concept = details.get("concept")
        if not concept:
            return {"action": "none"}
        try:
            r = self.jarvis.web_learner.learn_from_query(
                concept, max_sources=2
            )
            return {
                "action": "web_learn",
                "concept": concept,
                "facts": r.get("facts", 0),
            }
        except Exception as e:
            return {"action": "error", "error": str(e)}

    def _resolve_contradiction(self, details):
        try:
            r = self.jarvis.belief_revision.detect_and_resolve_all()
            return {
                "action": "resolve",
                "resolved": r.get("resolved", 0),
            }
        except Exception as e:
            return {"action": "error", "error": str(e)}

    def _learn_from_curiosity(self, details):
        """호기심 학습 결과 → 교차 검증 + 개념 형성."""
        concept = details.get("concept")
        if not concept:
            return {"action": "none"}
        try:
            # 1. 교차 검증
            verify_r = self.jarvis.fact_cross_verifier.verify_low_confidence_facts(
                limit=5
            )
            # 2. 개념 형성
            concept_r = self.jarvis.concept_former.form_all(limit=3)
            return {
                "action": "curiosity_followup",
                "concept": concept,
                "verified": verify_r.get("verified_count", 0),
                "formed": concept_r.get("formed", 0),
            }
        except Exception as e:
            return {"action": "error", "error": str(e)}

    def _learn_from_experiment(self, details):
        """실험 확인 → KB 반영."""
        hyp_id = details.get("hypothesis_id")
        if not hyp_id:
            return {"action": "none"}
        try:
            hyp = self.jarvis.hypothesis_store.get_hypothesis(hyp_id)
            if not hyp:
                return {"action": "none"}
            if hyp.kind == "fact_hypothesis":
                self.jarvis.knowledge.add_fact(
                    hyp.content["subject"],
                    hyp.content["predicate"],
                    hyp.content["object"],
                    source="experiment_confirmed",
                    confidence=0.75,
                )
                return {
                    "action": "fact_added",
                    "subject": hyp.content["subject"],
                }
            if hyp.kind == "causal_hypothesis":
                self.jarvis.causal.add_causal(
                    hyp.content["cause"],
                    hyp.content["effect"],
                    strength=0.75,
                    source="experiment_confirmed",
                )
                return {
                    "action": "causal_added",
                    "cause": hyp.content["cause"],
                }
        except Exception as e:
            return {"action": "error", "error": str(e)}
        return {"action": "none"}

    # ============================================================
    # 주기적 확인
    # ============================================================

    def check_and_run(self):
        now = int(time.time())
        last = self.last_triggered.get("_check", 0)
        if now - last < self.THROTTLE_SEC:
            return {"checked": False, "reason": "throttled"}
        self.last_triggered["_check"] = now

        try:
            contradictions = self.jarvis.knowledge.find_contradictions()
            if contradictions:
                self._trigger(
                    "contradiction",
                    {"count": len(contradictions)},
                )
        except Exception:
            pass

        try:
            weak = self.jarvis.performance_tracker.get_weak_answer_types(
                min_samples=self.LOW_ACCURACY_MIN_SAMPLES, limit=3
            )
            for w in weak:
                self._trigger(
                    "low_accuracy_type",
                    {
                        "answer_type": w["answer_type"],
                        "accuracy": w["accuracy"],
                    },
                )
        except Exception:
            pass

        return {"checked": True, "timestamp": now}

    # ============================================================
    # 통계
    # ============================================================

    def stats(self):
        return {
            "total_events": len(self.event_log),
            "recent": self.event_log[-1] if self.event_log else None,
            "by_type": self._count_by_type(),
        }

    def _count_by_type(self):
        counts = {}
        for e in self.event_log:
            t = e["event_type"]
            counts[t] = counts.get(t, 0) + 1
        return counts