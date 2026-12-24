"""Answer verification — 답변 정확도 검증.

껍데기에서 벗어나기 위한 첫 번째 변경 + semantic_verifier 통합.

문제:
- Jarvis._finalize의 success=True 하드코딩
- 모든 답변을 "성공"으로 기록 → 학습 신호 없음
- KB facts를 KB에서 재확인 → 순환 검증

해결:
- 답변을 실제로 검증해서 학습 신호 생성
- 검증 소스 우선순위: user_correction > kb_grounding > semantic > internal_consistency
- semantic_verifier로 순환 검증 탈출
"""
import time

from .semantic_verifier import SemanticVerifier


class AnswerVerifier:
    """답변 정확도 검증기."""

    def __init__(self, jarvis_ref, semantic_verifier=None):
        self.jarvis = jarvis_ref
        self.verification_log = []
        self.semantic_verifier = semantic_verifier

    # ============================================================
    # 메인 진입점
    # ============================================================

    def verify(self, answer, query, user_feedback=None):
        """답변 검증."""
        if not answer:
            return self._result(
                False, 0.0, "empty", {"reason": "no_answer"},
                needs_learning=True,
            )

        # 1. 사용자 정정이 있으면 최우선
        if user_feedback is not None:
            return self._verify_user_correction(answer, user_feedback)

        answer_type = answer.get("type", "unknown")

        # 2. 답변 유형별 검증
        if answer_type == "unknown":
            return self._result(
                False, 0.0, "unknown", {"query": query[:100]},
                needs_learning=True,
            )

        if answer_type in ("learned", "correction", "curious"):
            return self._result(
                True, 0.9, "user_interaction",
                {"type": answer_type},
                needs_learning=False,
            )

        if answer_type == "qa_answer":
            return self._verify_qa_answer(answer)
        if answer_type == "answer":
            return self._verify_knowledge_answer(answer, query)
        if answer_type == "causal":
            return self._verify_causal_answer(answer, query)
        if answer_type == "multi_hop":
            return self._verify_multi_hop(answer, query)
        if answer_type == "deep_qa":
            return self._verify_deep_qa(answer, query)
        if answer_type == "metaphor":
            return self._verify_metaphor(answer)
        if answer_type == "world":
            return self._verify_world(answer)
        if answer_type == "curriculum":
            return self._result(
                True, 0.7, "curriculum",
                {"next_count": len(answer.get("next", []))},
                needs_learning=False,
            )
        if answer_type == "creativity":
            return self._result(
                True, 0.5, "creativity",
                {"creation": bool(answer.get("creation"))},
                needs_learning=False,
            )
        if answer_type == "advice":
            return self._verify_advice(answer)
        if answer_type == "procedure":
            return self._verify_procedure(answer)

        return self._result(
            True, 0.5, "unverified",
            {"type": answer_type},
            needs_learning=False,
        )

    # ============================================================
    # 결과 생성
    # ============================================================

    def _result(self, correct, confidence, method, evidence,
                needs_learning=False):
        result = {
            "correct": bool(correct),
            "confidence": round(float(confidence), 3),
            "method": method,
            "evidence": evidence,
            "needs_learning": bool(needs_learning),
            "timestamp": int(time.time()),
        }
        self.verification_log.append(result)
        return result

    # ============================================================
    # 사용자 정정
    # ============================================================

    def _verify_user_correction(self, answer, user_feedback):
        if isinstance(user_feedback, bool):
            correct = user_feedback
            note = ""
        elif isinstance(user_feedback, dict):
            correct = bool(user_feedback.get("correct", False))
            note = user_feedback.get("note", "")
        else:
            correct = bool(user_feedback)
            note = ""

        return self._result(
            correct, 0.95, "user_correction",
            {"note": note},
            needs_learning=not correct,
        )

    # ============================================================
    # QA 답변
    # ============================================================

    def _verify_qa_answer(self, answer):
        pairs = answer.get("pairs", [])
        if not pairs:
            return self._result(
                False, 0.0, "kb_grounding",
                {"reason": "no_pairs"},
                needs_learning=True,
            )

        best = max(pairs, key=lambda p: p.get("confidence", 0.5))
        confidence = best.get("confidence", 0.5)
        question = best.get("question", "")

        kb_pairs = self.jarvis.knowledge.query_qa_pairs(
            question=question, limit=1
        )
        if kb_pairs:
            return self._result(
                True, confidence, "kb_grounding",
                {"question": question, "kb_match": True},
                needs_learning=False,
            )
        return self._result(
            False, confidence * 0.5, "kb_grounding",
            {"question": question, "kb_match": False},
            needs_learning=True,
        )

    # ============================================================
    # 지식 답변 (semantic_verifier 통합)
    # ============================================================

    def _verify_knowledge_answer(self, answer, query=None):
        """지식 답변: KB grounding + 의미적 검증."""
        kb_result = self._verify_kb_grounding(answer)

        # semantic_verifier가 있으면 의미적 검증 추가
        if self.semantic_verifier is not None and query is not None:
            semantic_result = self.semantic_verifier.verify(answer, query)
            # 둘 다 통과해야 correct
            correct = kb_result["correct"] and semantic_result["correct"]
            confidence = min(
                kb_result["confidence"],
                semantic_result["confidence"],
            )
            evidence = {
                "kb": kb_result.get("evidence"),
                "semantic_issues": semantic_result.get("issues", []),
                "semantic_confidence": semantic_result["confidence"],
            }
            return self._result(
                correct, confidence, "kb+semantic", evidence,
                needs_learning=not correct,
            )

        return kb_result

    def _verify_kb_grounding(self, answer):
        """KB grounding 검증 (기존 로직)."""
        facts = answer.get("facts", [])
        inferences = answer.get("inferences", [])
        transfers = answer.get("transfers", [])

        if not (facts or inferences or transfers):
            return self._result(
                False, 0.0, "kb_grounding",
                {"reason": "empty"},
                needs_learning=True,
            )

        verified = 0
        total = 0
        evidence = {
            "facts_verified": 0,
            "facts_total": len(facts),
            "inferences_verified": 0,
            "inferences_total": len(inferences),
            "transfers_verified": 0,
            "transfers_total": len(transfers),
        }

        for f in facts:
            total += 1
            kb_facts = self.jarvis.knowledge.query_facts(
                subject=f.get("subject"),
                predicate=f.get("predicate"),
                obj=f.get("object"),
            )
            if kb_facts:
                verified += 1
                evidence["facts_verified"] += 1

        for inf in inferences:
            total += 1
            is_a, conf, reason = self.jarvis.inference.is_a(
                inf.get("subject"), inf.get("object")
            )
            if is_a:
                verified += 1
                evidence["inferences_verified"] += 1

        for tr in transfers:
            total += 1
            has, source, conf = self.jarvis.graph.inherits_property(
                tr.get("subject"), tr.get("property")
            )
            if has:
                verified += 1
                evidence["transfers_verified"] += 1

        if total == 0:
            return self._result(
                False, 0.0, "kb_grounding", evidence,
                needs_learning=True,
            )

        ratio = verified / total
        correct = ratio >= 0.5
        return self._result(
            correct, ratio, "kb_grounding", evidence,
            needs_learning=not correct,
        )

    # ============================================================
    # 인과 답변 (semantic_verifier 통합)
    # ============================================================

    def _verify_causal_answer(self, answer, query=None):
        if "effects" in answer:
            cause = answer.get("cause")
            effects = answer.get("effects", [])
            kb_effects = self.jarvis.causal.get_effects(cause)
            kb_names = {e["effect"] for e in kb_effects}
            verified = sum(
                1 for e in effects if e.get("effect") in kb_names
            )
            total = len(effects)
        elif "causes" in answer:
            effect = answer.get("effect")
            causes = answer.get("causes", [])
            kb_causes = self.jarvis.causal.get_causes(effect)
            kb_names = {c["cause"] for c in kb_causes}
            verified = sum(
                1 for c in causes if c.get("cause") in kb_names
            )
            total = len(causes)
        else:
            return self._result(
                False, 0.0, "kb_grounding",
                {"reason": "no_causal_data"},
                needs_learning=True,
            )

        if total == 0:
            return self._result(
                False, 0.0, "kb_grounding",
                {"reason": "empty"},
                needs_learning=True,
            )

        ratio = verified / total
        return self._result(
            ratio >= 0.5, ratio, "kb_grounding",
            {"verified": verified, "total": total},
            needs_learning=ratio < 0.5,
        )

    # ============================================================
    # 다단계 추론
    # ============================================================

    def _verify_multi_hop(self, answer, query=None):
        paths = answer.get("paths", [])
        if not paths:
            return self._result(
                False, 0.0, "kb_grounding",
                {"reason": "no_paths"},
                needs_learning=True,
            )

        best = max(paths, key=lambda p: p.get("confidence", 0))
        confidence = best.get("confidence", 0)

        start = answer.get("start")
        goal = answer.get("goal")
        if start and goal:
            recheck = self.jarvis.multi_hop.reason(
                start, goal, max_hops=4
            )
            if recheck:
                return self._result(
                    True, confidence, "kb_grounding",
                    {
                        "path_verified": True,
                        "hops": best.get("hops", 0),
                    },
                    needs_learning=False,
                )

        return self._result(
            False, confidence * 0.5, "kb_grounding",
            {"path_verified": False},
            needs_learning=True,
        )

    # ============================================================
    # 심화 QA
    # ============================================================

    def _verify_deep_qa(self, answer, query=None):
        inner = answer.get("answer")
        if not inner:
            return self._result(
                False, 0.0, "kb_grounding",
                {"reason": "no_inner"},
                needs_learning=True,
            )

        inner_type = inner.get("type")

        if inner_type == "definition":
            concept = inner.get("concept")
            facts = inner.get("facts", [])
            kb_facts = self.jarvis.knowledge.query_facts(
                subject=concept
            )
            if kb_facts and facts:
                return self._result(
                    True, 0.7, "kb_grounding",
                    {"concept": concept, "kb_facts": len(kb_facts)},
                    needs_learning=False,
                )
            return self._result(
                False, 0.2, "kb_grounding",
                {"concept": concept, "kb_facts": 0},
                needs_learning=True,
            )

        if inner_type == "causal":
            return self._verify_causal_answer(inner, query)
        if inner_type == "comparison":
            return self._result(
                True, 0.6, "kb_grounding",
                {"type": "comparison"},
                needs_learning=False,
            )
        if inner_type == "multi_hop":
            return self._verify_multi_hop(inner, query)
        if inner_type == "general":
            return self._verify_knowledge_answer(inner, query)
        if inner_type == "procedural":
            return self._result(
                True, 0.6, "kb_grounding",
                {"type": "procedural"},
                needs_learning=False,
            )

        return self._result(
            True, 0.5, "unverified",
            {"inner_type": inner_type},
            needs_learning=False,
        )

    # ============================================================
    # 은유
    # ============================================================

    def _verify_metaphor(self, answer):
        metaphors = answer.get("metaphors", [])
        if not metaphors:
            return self._result(
                False, 0.0, "kb_grounding",
                {"reason": "no_metaphors"},
                needs_learning=True,
            )
        return self._result(
            True, 0.6, "hypothesis",
            {"count": len(metaphors)},
            needs_learning=False,
        )

    # ============================================================
    # 세계 모델
    # ============================================================

    def _verify_world(self, answer):
        physical = answer.get("physical")
        if not physical:
            return self._result(
                False, 0.0, "kb_grounding",
                {"reason": "no_physical"},
                needs_learning=True,
            )
        return self._result(
            True, 0.7, "kb_grounding",
            {"physical": True},
            needs_learning=False,
        )

    # ============================================================
    # 조언
    # ============================================================

    def _verify_advice(self, answer):
        advice = answer.get("advice")
        if not advice:
            return self._result(
                False, 0.0, "kb_grounding",
                {"reason": "no_advice"},
                needs_learning=True,
            )
        if isinstance(advice, dict):
            conf = advice.get("confidence", 0.5)
            return self._result(
                conf >= 0.5, conf, "kb_grounding",
                {"confidence": conf},
                needs_learning=conf < 0.5,
            )
        return self._result(
            True, 0.5, "unverified", {},
            needs_learning=False,
        )

    # ============================================================
    # 절차
    # ============================================================

    def _verify_procedure(self, answer):
        name = answer.get("name")
        if not name:
            return self._result(
                False, 0.0, "kb_grounding",
                {"reason": "no_name"},
                needs_learning=True,
            )
        proc = self.jarvis.procedural.get(name)
        if proc:
            return self._result(
                True, 0.8, "kb_grounding",
                {"name": name},
                needs_learning=False,
            )
        return self._result(
            False, 0.0, "kb_grounding",
            {"name": name, "found": False},
            needs_learning=True,
        )

    # ============================================================
    # 통계
    # ============================================================

    def stats(self):
        total = len(self.verification_log)
        if total == 0:
            return {
                "total": 0,
                "correct": 0,
                "correct_rate": 0.0,
                "needs_learning": 0,
                "by_method": {},
                "recent": None,
            }

        correct = sum(1 for v in self.verification_log if v["correct"])
        needs_learning = sum(
            1 for v in self.verification_log if v["needs_learning"]
        )
        by_method = {}
        for v in self.verification_log:
            m = v["method"]
            by_method[m] = by_method.get(m, 0) + 1

        return {
            "total": total,
            "correct": correct,
            "correct_rate": round(correct / total, 3),
            "needs_learning": needs_learning,
            "by_method": by_method,
            "recent": self.verification_log[-1],
        }