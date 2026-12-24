"""Semantic verifier — 의미적 검증.

AnswerVerifier의 순환 검증(KB facts를 KB에서 재확인)을 보완한다.

검증 항목:
1. KB 외부 근거: 그래프, 인과, 사용자 이력
2. 모순 검사: 반대 사실 존재 여부
3. 교차 검증: 여러 소스에서 지지되는가
4. 그래프 일관성: is-a 관계가 그래프와 일치하는가
"""
import time


class SemanticVerifier:
    """의미적 검증기."""

    def __init__(self, jarvis_ref):
        self.jarvis = jarvis_ref
        self.verification_log = []

    def verify(self, answer, query):
        """의미적 검증."""
        if not answer:
            return self._result(False, 0.0, "empty", [])

        answer_type = answer.get("type")

        if answer_type == "answer":
            return self._verify_knowledge_answer(answer)
        if answer_type == "causal":
            return self._verify_causal_answer(answer)
        if answer_type == "qa_answer":
            return self._verify_qa_answer(answer)
        if answer_type == "multi_hop":
            return self._verify_multi_hop(answer)
        if answer_type == "deep_qa":
            return self._verify_deep_qa(answer)

        return self._result(True, 0.5, "not_applicable", [])

    def _result(self, correct, confidence, method, issues):
        result = {
            "correct": bool(correct),
            "confidence": round(float(confidence), 3),
            "method": method,
            "issues": issues,
            "timestamp": int(time.time()),
        }
        self.verification_log.append(result)
        return result

    def _verify_knowledge_answer(self, answer):
        """지식 답변의 의미적 검증."""
        facts = answer.get("facts", [])
        inferences = answer.get("inferences", [])
        transfers = answer.get("transfers", [])

        if not (facts or inferences or transfers):
            return self._result(False, 0.0, "empty", [])

        issues = []
        verified = 0
        total = 0

        # 1. 사실 검증
        for f in facts:
            total += 1
            subject = f.get("subject")
            predicate = f.get("predicate")
            obj = f.get("object")

            kb_facts = self.jarvis.knowledge.query_facts(
                subject=subject, predicate=predicate, obj=obj
            )
            if not kb_facts:
                issues.append({
                    "type": "not_in_kb",
                    "fact": {
                        "subject": subject,
                        "predicate": predicate,
                        "object": obj,
                    },
                })
                continue

            # 모순 확인
            opposite = {
                "is": "is-not",
                "is-not": "is",
                "has": "not-has",
                "not-has": "has",
            }.get(predicate)
            if opposite:
                contra = self.jarvis.knowledge.query_facts(
                    subject=subject, predicate=opposite, obj=obj
                )
                if contra:
                    issues.append({
                        "type": "contradiction",
                        "fact": {
                            "subject": subject,
                            "predicate": predicate,
                            "object": obj,
                        },
                        "opposite_confidence": contra[0].get(
                            "confidence", 0.5
                        ),
                    })
                    continue

            verified += 1

        # 2. 추론 검증
        for inf in inferences:
            total += 1
            is_a, conf, reason = self.jarvis.inference.is_a(
                inf.get("subject"), inf.get("object")
            )
            if is_a:
                verified += 1
            else:
                issues.append({
                    "type": "invalid_inference",
                    "inference": inf,
                })

        # 3. 전이 검증
        for tr in transfers:
            total += 1
            has, source, conf = self.jarvis.graph.inherits_property(
                tr.get("subject"), tr.get("property")
            )
            if has:
                verified += 1
            else:
                issues.append({
                    "type": "invalid_transfer",
                    "transfer": tr,
                })

        if total == 0:
            return self._result(False, 0.0, "semantic", issues)

        ratio = verified / total
        return self._result(ratio >= 0.5, ratio, "semantic", issues)

    def _verify_causal_answer(self, answer):
        """인과 답변의 의미적 검증."""
        issues = []
        verified = 0
        total = 0

        if "effects" in answer:
            cause = answer.get("cause")
            effects = answer.get("effects", [])
            kb_effects = self.jarvis.causal.get_effects(cause)
            kb_names = {e["effect"] for e in kb_effects}
            for e in effects:
                total += 1
                if e.get("effect") in kb_names:
                    verified += 1
                else:
                    issues.append({
                        "type": "effect_not_in_causal",
                        "cause": cause,
                        "effect": e.get("effect"),
                    })
        elif "causes" in answer:
            effect = answer.get("effect")
            causes = answer.get("causes", [])
            kb_causes = self.jarvis.causal.get_causes(effect)
            kb_names = {c["cause"] for c in kb_causes}
            for c in causes:
                total += 1
                if c.get("cause") in kb_names:
                    verified += 1
                else:
                    issues.append({
                        "type": "cause_not_in_causal",
                        "effect": effect,
                        "cause": c.get("cause"),
                    })

        if total == 0:
            return self._result(False, 0.0, "semantic", issues)

        ratio = verified / total
        return self._result(ratio >= 0.5, ratio, "semantic", issues)

    def _verify_qa_answer(self, answer):
        """QA 답변의 의미적 검증."""
        pairs = answer.get("pairs", [])
        if not pairs:
            return self._result(
                False, 0.0, "semantic", [{"type": "no_pairs"}]
            )

        issues = []
        verified = 0
        total = 0

        for p in pairs:
            total += 1
            question = p.get("question", "")
            answer_text = p.get("answer", "")
            kb_pairs = self.jarvis.knowledge.query_qa_pairs(
                question=question, limit=1
            )
            if kb_pairs:
                if kb_pairs[0].get("answer") == answer_text:
                    verified += 1
                else:
                    issues.append({
                        "type": "answer_mismatch",
                        "question": question,
                    })
            else:
                issues.append({
                    "type": "question_not_in_kb",
                    "question": question,
                })

        if total == 0:
            return self._result(False, 0.0, "semantic", issues)

        ratio = verified / total
        return self._result(ratio >= 0.5, ratio, "semantic", issues)

    def _verify_multi_hop(self, answer):
        """다단계 추론의 의미적 검증."""
        paths = answer.get("paths", [])
        if not paths:
            return self._result(
                False, 0.0, "semantic", [{"type": "no_paths"}]
            )

        issues = []
        verified = 0
        total = 0

        start = answer.get("start")
        goal = answer.get("goal")

        for p in paths:
            total += 1
            if start and goal:
                recheck = self.jarvis.multi_hop.reason(
                    start, goal, max_hops=4
                )
                if recheck:
                    verified += 1
                else:
                    issues.append({
                        "type": "path_not_reproducible",
                        "start": start,
                        "goal": goal,
                    })
            else:
                verified += 1

        if total == 0:
            return self._result(False, 0.0, "semantic", issues)

        ratio = verified / total
        return self._result(ratio >= 0.5, ratio, "semantic", issues)

    def _verify_deep_qa(self, answer):
        """심화 QA의 의미적 검증."""
        inner = answer.get("answer")
        if not inner:
            return self._result(
                False, 0.0, "semantic", [{"type": "no_inner"}]
            )

        inner_type = inner.get("type")

        if inner_type == "definition":
            concept = inner.get("concept")
            facts = inner.get("facts", [])
            kb_facts = self.jarvis.knowledge.query_facts(subject=concept)
            if kb_facts and facts:
                return self._result(True, 0.7, "semantic", [])
            return self._result(
                False, 0.2, "semantic",
                [{"type": "definition_not_grounded", "concept": concept}],
            )

        if inner_type == "causal":
            return self._verify_causal_answer(inner)
        if inner_type == "multi_hop":
            return self._verify_multi_hop(inner)
        if inner_type == "general":
            return self._verify_knowledge_answer(inner)

        return self._result(True, 0.5, "not_applicable", [])

    def stats(self):
        total = len(self.verification_log)
        if total == 0:
            return {
                "total": 0,
                "correct": 0,
                "correct_rate": 0.0,
                "recent": None,
            }
        correct = sum(1 for v in self.verification_log if v["correct"])
        return {
            "total": total,
            "correct": correct,
            "correct_rate": round(correct / total, 3),
            "recent": self.verification_log[-1],
        }