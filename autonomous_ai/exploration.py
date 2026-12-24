"""Exploration loop — 자율 탐색 루프.

수정 사항:
- attempt_goal이 실제로 jarvis.respond를 호출해 목표를 시도
- pursue_curiosity가 학습 유효성을 검증
- 탐색 결과를 답변 파이프라인에 반영 (learning_scheduler 이벤트)
"""
from collections import deque
import re
import threading
import time


class ExplorationLoop:
    """자율 탐색 루프."""

    def __init__(self, jarvis_ref):
        self.jarvis = jarvis_ref
        self.running = False
        self.thread = None
        self.interval_sec = 60
        self.idle_threshold_sec = 60
        self.last_activity = time.time()
        self.exploration_log = deque(maxlen=100)
        self._stop_event = threading.Event()
        self._lock = threading.RLock()

    # ============================================================
    # 시작/중지
    # ============================================================

    def start(self, interval_sec=60, idle_threshold_sec=60):
        if self.running:
            return {"started": False, "reason": "already_running"}

        self.interval_sec = max(5, int(interval_sec))
        self.idle_threshold_sec = max(5, int(idle_threshold_sec))
        self.running = True
        self._stop_event.clear()
        self.thread = threading.Thread(
            target=self._run_loop,
            daemon=True,
            name="ExplorationLoop",
        )
        self.thread.start()
        return {
            "started": True,
            "interval_sec": self.interval_sec,
            "idle_threshold_sec": self.idle_threshold_sec,
        }

    def stop(self, timeout=5):
        if not self.running:
            return {"stopped": False, "reason": "not_running"}
        self.running = False
        self._stop_event.set()
        if self.thread:
            self.thread.join(timeout=timeout)
        return {"stopped": True}

    def is_running(self):
        return self.running

    def mark_activity(self):
        self.last_activity = time.time()

    def is_idle(self):
        return (time.time() - self.last_activity) >= self.idle_threshold_sec

    def idle_seconds(self):
        return round(time.time() - self.last_activity, 1)

    # ============================================================
    # 메인 루프
    # ============================================================

    def _run_loop(self):
        while self.running and not self._stop_event.is_set():
            try:
                if self.is_idle():
                    self._explore_cycle()
            except Exception as e:
                self.exploration_log.append({
                    "error": str(e),
                    "timestamp": int(time.time()),
                })
            self._stop_event.wait(self.interval_sec)

    def _explore_cycle(self):
        results = {}

        with self._lock:
            try:
                results["goals"] = self.attempt_pending_goals(limit=2)
            except Exception as e:
                results["goals"] = {"error": str(e)}

            try:
                results["curiosity"] = self.pursue_curiosity(limit=2)
            except Exception as e:
                results["curiosity"] = {"error": str(e)}

            try:
                results["semantic"] = self.resolve_semantic_questions(limit=2)
            except Exception as e:
                results["semantic"] = {"error": str(e)}

            try:
                results["autonomy"] = self.jarvis.autonomy.run_cycle(topic=None)
            except Exception as e:
                results["autonomy"] = {"error": str(e)}

            try:
                results["dream"] = self.jarvis.dream.dream(n_dreams=2)
            except Exception as e:
                results["dream"] = {"error": str(e)}

            try:
                results["consolidation"] = self.jarvis.consolidation.consolidate()
            except Exception as e:
                results["consolidation"] = {"error": str(e)}

            try:
                results["goal_evolution"] = self.jarvis.goal_evolution.auto_evolve()
            except Exception as e:
                results["goal_evolution"] = {"error": str(e)}

        record = {
            "timestamp": int(time.time()),
            "results": results,
        }
        self.exploration_log.append(record)
        return record

    # ============================================================
    # 1. 목표 실행 (실제 respond 호출)
    # ============================================================

    def attempt_goal(self, goal_id):
        """목표를 실제로 시도.

        수정: jarvis.respond를 호출해 실제 답변 파이프라인을 통과시킨다.
        - respond가 unknown이 아니면 성공
        - unknown이면 웹 학습 시도
        """
        goal = self.jarvis.goal_evolution.get_goal_by_id(goal_id)
        if not goal:
            return {"attempted": False, "reason": "goal_not_found"}

        description = goal.get("description", "")
        if not description:
            return {"attempted": False, "reason": "no_description"}

        success = False
        result = {}

        # 1. 실제 respond 호출 (답변 파이프라인 통과)
        try:
            response = self.jarvis.respond(description)
            rtype = response.get("type", "unknown")
            if rtype != "unknown":
                success = True
                result = {
                    "source": "respond",
                    "answer_type": rtype,
                    "text": response.get("text", "")[:100],
                }
            else:
                result = {
                    "source": "respond",
                    "answer_type": "unknown",
                }
        except Exception as e:
            result = {"source": "respond", "error": str(e)}

        # 2. 실패 → 웹 학습
        if not success:
            try:
                r = self.jarvis.web_learner.learn_from_query(
                    description, max_sources=2
                )
                if r.get("facts", 0) > 0:
                    success = True
                    result = {
                        "source": "web",
                        "facts": r["facts"],
                        "sources": r["sources"],
                    }
            except Exception:
                pass

        # 3. 결과 기록
        try:
            self.jarvis.goal_evolution.record_attempt(goal_id, success)
        except Exception:
            pass

        return {
            "attempted": True,
            "goal_id": goal_id,
            "description": description[:50],
            "success": success,
            "result": result,
        }

    def attempt_pending_goals(self, limit=3):
        try:
            goals = self.jarvis.goal_evolution.get_pending_goals(limit=limit)
        except Exception as e:
            return {"attempted": 0, "error": str(e)}

        results = []
        for g in goals:
            r = self.attempt_goal(g["id"])
            results.append(r)

        return {
            "attempted": len(results),
            "successes": sum(1 for r in results if r.get("success")),
            "details": results,
        }

    # ============================================================
    # 2. 호기심 추구 (유효성 검증)
    # ============================================================

    def pursue_curiosity(self, limit=3):
        """호기심 갭을 실제로 탐색 + 학습 유효성 검증."""
        try:
            gaps = self.jarvis.curiosity.find_gaps(limit=limit)
        except Exception as e:
            return {"pursued": 0, "error": str(e)}

        results = []
        for gap in gaps:
            concept = gap.get("concept") or gap.get("subject")
            if not concept:
                continue

            try:
                r = self.jarvis.web_learner.learn_from_query(
                    concept, max_sources=2
                )
                facts_learned = r.get("facts", 0)

                # 유효성 검증: 실제로 KB에 새 사실이 들어왔는가
                kb_facts = self.jarvis.knowledge.query_facts(
                    subject=concept
                )
                verified = len(kb_facts) > 0

                results.append({
                    "concept": concept,
                    "gap_type": gap.get("type"),
                    "facts": facts_learned,
                    "sources": r.get("sources", 0),
                    "verified": verified,
                    "kb_fact_count": len(kb_facts),
                })

                # 학습 유효성 검증 결과를 learning_scheduler에 전달
                if verified:
                    try:
                        self.jarvis.learning_scheduler._trigger(
                            "curiosity_learned",
                            {
                                "concept": concept,
                                "facts": facts_learned,
                            },
                        )
                    except Exception:
                        pass
            except Exception as e:
                results.append({
                    "concept": concept,
                    "error": str(e),
                })

        return {
            "pursued": len(results),
            "total_facts": sum(r.get("facts", 0) for r in results),
            "verified_count": sum(
                1 for r in results if r.get("verified")
            ),
            "details": results,
        }

    # ============================================================
    # 3. 의미 질문 자기 해결
    # ============================================================

    def resolve_semantic_questions(self, limit=2):
        try:
            questions = self.jarvis.semantic_curiosity.generate_questions(
                limit=limit
            )
        except Exception as e:
            return {"attempted": 0, "error": str(e)}

        results = []
        for q in questions:
            r = self._try_resolve_question(q)
            results.append({
                "question": q["question"][:60],
                "type": q["type"],
                **r,
            })
            if r.get("resolved"):
                self.jarvis.semantic_curiosity.asked_questions.add(
                    q["question"]
                )

        return {
            "attempted": len(results),
            "resolved": sum(1 for r in results if r.get("resolved")),
            "details": results,
        }

    def _try_resolve_question(self, question):
        q_type = question.get("type")
        context = question.get("context", {})

        try:
            if q_type == "causal_verification":
                cause = context.get("cause")
                effect = context.get("effect")
                effects = self.jarvis.causal.get_effects(cause)
                for e in effects:
                    if e["effect"] == effect:
                        if e.get("strength", 0) >= 0.7:
                            return {
                                "resolved": True,
                                "source": "kb",
                                "answer": "yes",
                            }

            elif q_type == "contradiction_resolution":
                subject = context.get("subject")
                obj = context.get("object")
                f_is = self.jarvis.knowledge.query_facts(
                    subject=subject, predicate="is", obj=obj
                )
                f_not = self.jarvis.knowledge.query_facts(
                    subject=subject, predicate="is-not", obj=obj
                )
                if f_is and f_not:
                    c1 = f_is[0].get("confidence", 0.5)
                    c2 = f_not[0].get("confidence", 0.5)
                    if abs(c1 - c2) > 0.3:
                        winner = "is" if c1 > c2 else "is-not"
                        loser = "is-not" if winner == "is" else "is"
                        self.jarvis.knowledge.conn.execute(
                            """UPDATE facts SET confidence = confidence * 0.3
                               WHERE subject = ? AND predicate = ? AND object = ?""",
                            (subject, loser, obj),
                        )
                        self.jarvis.knowledge.conn.commit()
                        return {
                            "resolved": True,
                            "source": "kb",
                            "answer": winner,
                        }

            elif q_type == "inheritance_verification":
                child = context.get("child")
                prop = context.get("property")
                has, source, conf = self.jarvis.graph.inherits_property(
                    child, prop
                )
                if has:
                    return {
                        "resolved": True,
                        "source": "kb",
                        "answer": "yes",
                    }

            elif q_type == "relation_discovery":
                a = context.get("a")
                b = context.get("b")
                if a and b:
                    a_parents = {
                        p for p, _ in self.jarvis.graph.get_parents(a)
                    }
                    b_parents = {
                        p for p, _ in self.jarvis.graph.get_parents(b)
                    }
                    if a_parents & b_parents:
                        return {
                            "resolved": True,
                            "source": "kb",
                            "answer": "same_parent",
                        }
        except Exception:
            pass

        try:
            query = question.get("question", "")
            if query:
                r = self.jarvis.web_learner.learn_from_query(
                    query, max_sources=1
                )
                if r.get("facts", 0) > 0:
                    return {
                        "resolved": True,
                        "source": "web",
                        "facts": r["facts"],
                    }
        except Exception:
            pass

        return {"resolved": False, "needs_user": True}

    # ============================================================
    # 유틸
    # ============================================================

    def _extract_concepts(self, text):
        words = re.findall(r"[가-힣A-Za-z]{2,}", text)
        return words[:5]

    # ============================================================
    # 학습 보고
    # ============================================================

    def get_learned_summary(self, limit=5):
        recent = []

        try:
            if hasattr(self.jarvis, 'web_learner'):
                for entry in self.jarvis.web_learner.learning_log[-limit:]:
                    recent.append({
                        "type": "web_learn",
                        "query": entry.get("query"),
                        "facts": entry.get("facts", 0),
                        "sources": entry.get("sources", 0),
                    })
        except Exception:
            pass

        try:
            for entry in list(self.exploration_log)[-limit:]:
                if "results" in entry:
                    results = entry["results"]
                    if results.get("goals", {}).get("successes", 0) > 0:
                        recent.append({
                            "type": "goal_success",
                            "count": results["goals"]["successes"],
                        })
                    if results.get("curiosity", {}).get("total_facts", 0) > 0:
                        recent.append({
                            "type": "curiosity_pursued",
                            "facts": results["curiosity"]["total_facts"],
                        })
        except Exception:
            pass

        return {
            "recent": recent[-limit:],
            "total_explorations": len(self.exploration_log),
        }

    def stats(self):
        return {
            "running": self.running,
            "interval_sec": self.interval_sec,
            "idle_threshold_sec": self.idle_threshold_sec,
            "idle_seconds": self.idle_seconds(),
            "total_explorations": len(self.exploration_log),
            "recent": (
                list(self.exploration_log)[-1]
                if self.exploration_log else None
            ),
        }