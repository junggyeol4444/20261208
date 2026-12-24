"""Blame analyzer — 실패 원인 분석기.

껍데기 탈출 5단계.

문제:
- DirectBlameAssigner는 예측을 생성한 가설을 그대로 반환
- "왜 실패했는지"에 대한 인과 분석이 없음
- RepairEngine이 수정은 하지만, 원인 분석이 부족하면 잘못된 수정을 함

해결:
- 실패한 답변/예측에 대해 원인 분석
- 원인 유형:
  - fact_error: 사실이 틀림
  - rule_error: 규칙이 틀림
  - context_error: 컨텍스트 오류
  - retrieval_error: 검색 실패
  - reasoning_error: 추론 오류
  - knowledge_gap: 지식 부재
- 각 원인에 대한 증거 수집
- RepairEngine이 이 분석을 사용하도록 연결
"""
import time


class BlameAnalyzer:
    """실패 원인 분석기."""

    def __init__(self, jarvis_ref):
        self.jarvis = jarvis_ref
        self.analysis_log = []

    # ============================================================
    # 메인 진입점
    # ============================================================

    def analyze_answer_failure(self, query, answer, verification):
        """답변 실패 원인 분석."""
        if not answer:
            return self._result(
                "knowledge_gap", 0.9,
                {"reason": "no_answer"},
            )

        answer_type = answer.get("type", "unknown")

        if answer_type == "unknown":
            return self._analyze_unknown(query)

        if answer_type == "answer":
            return self._analyze_knowledge_answer(query, answer)

        if answer_type == "causal":
            return self._analyze_causal_answer(query, answer)

        if answer_type == "qa_answer":
            return self._analyze_qa_answer(query, answer)

        if answer_type == "multi_hop":
            return self._analyze_multi_hop(query, answer)

        if answer_type == "deep_qa":
            return self._analyze_deep_qa(query, answer)

        if answer_type == "metaphor":
            return self._result(
                "rule_error", 0.6,
                {"type": "metaphor", "reason": "metaphor invalid"},
            )

        if answer_type == "world":
            return self._result(
                "fact_error", 0.7,
                {"type": "world", "reason": "physical fact wrong"},
            )

        if answer_type == "advice":
            return self._result(
                "reasoning_error", 0.6,
                {"type": "advice", "reason": "advice not relevant"},
            )

        if answer_type == "procedure":
            return self._result(
                "knowledge_gap", 0.7,
                {"type": "procedure", "reason": "procedure not found"},
            )

        return self._result(
            "unknown", 0.5,
            {"type": answer_type},
        )

    # ============================================================
    # 원인별 분석
    # ============================================================

    def _analyze_unknown(self, query):
        """unknown → 지식 부재."""
        # KB에 관련 사실이 있는지 확인
        words = query.split()
        stems = []
        for word in words:
            stem, _ = self.jarvis.morphology.strip(word)
            if stem and len(stem) >= 2:
                stems.append(stem)

        kb_facts = 0
        for stem in stems:
            kb_facts += len(
                self.jarvis.knowledge.query_facts(subject=stem)
            )

        if kb_facts == 0:
            return self._result(
                "knowledge_gap", 0.95,
                {"reason": "no_kb_facts", "stems": stems},
            )
        return self._result(
            "retrieval_error", 0.7,
            {"reason": "kb_facts_exist_but_not_found",
             "kb_facts": kb_facts, "stems": stems},
        )

    def _analyze_knowledge_answer(self, query, answer):
        """지식 답변 실패 → 사실 오류 vs 추론 오류."""
        facts = answer.get("facts", [])
        inferences = answer.get("inferences", [])
        transfers = answer.get("transfers", [])

        # 1. 사실이 KB에 없는가?
        missing_facts = 0
        for f in facts:
            kb_facts = self.jarvis.knowledge.query_facts(
                subject=f.get("subject"),
                predicate=f.get("predicate"),
                obj=f.get("object"),
            )
            if not kb_facts:
                missing_facts += 1

        if facts and missing_facts == len(facts):
            return self._result(
                "fact_error", 0.9,
                {"reason": "all_facts_missing_from_kb",
                 "missing": missing_facts, "total": len(facts)},
            )

        # 2. 추론이 성립하지 않는가?
        invalid_inferences = 0
        for inf in inferences:
            is_a, _, _ = self.jarvis.inference.is_a(
                inf.get("subject"), inf.get("object")
            )
            if not is_a:
                invalid_inferences += 1

        if inferences and invalid_inferences == len(inferences):
            return self._result(
                "reasoning_error", 0.85,
                {"reason": "all_inferences_invalid",
                 "invalid": invalid_inferences, "total": len(inferences)},
            )

        # 3. 전이가 성립하지 않는가?
        invalid_transfers = 0
        for tr in transfers:
            has, _, _ = self.jarvis.graph.inherits_property(
                tr.get("subject"), tr.get("property")
            )
            if not has:
                invalid_transfers += 1

        if transfers and invalid_transfers == len(transfers):
            return self._result(
                "reasoning_error", 0.85,
                {"reason": "all_transfers_invalid",
                 "invalid": invalid_transfers, "total": len(transfers)},
            )

        # 4. 낮은 신뢰도 사실이 많은가?
        low_conf = 0
        for f in facts:
            if f.get("confidence", 0.5) < 0.4:
                low_conf += 1

        if facts and low_conf / len(facts) >= 0.5:
            return self._result(
                "fact_error", 0.7,
                {"reason": "many_low_confidence_facts",
                 "low_conf": low_conf, "total": len(facts)},
            )

        return self._result(
            "fact_error", 0.6,
            {"reason": "partial_failure",
             "missing_facts": missing_facts,
             "invalid_inferences": invalid_inferences,
             "invalid_transfers": invalid_transfers},
        )

    def _analyze_causal_answer(self, query, answer):
        """인과 답변 실패 → 인과 사실 오류 vs 추론 오류."""
        if "effects" in answer:
            cause = answer.get("cause")
            effects = answer.get("effects", [])
            kb_effects = self.jarvis.causal.get_effects(cause)
            kb_names = {e["effect"] for e in kb_effects}
            missing = sum(
                1 for e in effects if e.get("effect") not in kb_names
            )
            if missing == len(effects):
                return self._result(
                    "fact_error", 0.9,
                    {"reason": "all_effects_missing",
                     "cause": cause, "missing": missing},
                )
            return self._result(
                "fact_error", 0.6,
                {"reason": "partial_effects_missing",
                 "cause": cause, "missing": missing},
            )

        if "causes" in answer:
            effect = answer.get("effect")
            causes = answer.get("causes", [])
            kb_causes = self.jarvis.causal.get_causes(effect)
            kb_names = {c["cause"] for c in kb_causes}
            missing = sum(
                1 for c in causes if c.get("cause") not in kb_names
            )
            if missing == len(causes):
                return self._result(
                    "fact_error", 0.9,
                    {"reason": "all_causes_missing",
                     "effect": effect, "missing": missing},
                )
            return self._result(
                "fact_error", 0.6,
                {"reason": "partial_causes_missing",
                 "effect": effect, "missing": missing},
            )

        return self._result(
            "fact_error", 0.5,
            {"reason": "no_causal_data"},
        )

    def _analyze_qa_answer(self, query, answer):
        """QA 답변 실패 → QA쌍 신뢰도 문제 vs 검색 오류."""
        pairs = answer.get("pairs", [])
        if not pairs:
            return self._result(
                "retrieval_error", 0.8,
                {"reason": "no_pairs"},
            )

        best = max(pairs, key=lambda p: p.get("confidence", 0.5))
        confidence = best.get("confidence", 0.5)
        question = best.get("question", "")

        # KB에 실제로 있는지 확인
        kb_pairs = self.jarvis.knowledge.query_qa_pairs(
            question=question, limit=1
        )
        if not kb_pairs:
            return self._result(
                "retrieval_error", 0.8,
                {"reason": "pair_not_in_kb", "question": question},
            )

        if confidence < 0.5:
            return self._result(
                "fact_error", 0.7,
                {"reason": "low_confidence_pair",
                 "confidence": confidence, "question": question},
            )

        return self._result(
            "fact_error", 0.5,
            {"reason": "qa_answer_wrong",
             "confidence": confidence, "question": question},
        )

    def _analyze_multi_hop(self, query, answer):
        """다단계 추론 실패 → 경로 오류."""
        paths = answer.get("paths", [])
        if not paths:
            return self._result(
                "retrieval_error", 0.8,
                {"reason": "no_paths"},
            )

        start = answer.get("start")
        goal = answer.get("goal")
        if start and goal:
            recheck = self.jarvis.multi_hop.reason(
                start, goal, max_hops=4
            )
            if not recheck:
                return self._result(
                    "reasoning_error", 0.9,
                    {"reason": "path_not_reproducible",
                     "start": start, "goal": goal},
                )

        best = max(paths, key=lambda p: p.get("confidence", 0))
        if best.get("confidence", 0) < 0.4:
            return self._result(
                "reasoning_error", 0.7,
                {"reason": "low_confidence_path",
                 "confidence": best.get("confidence")},
            )

        return self._result(
            "reasoning_error", 0.5,
            {"reason": "path_wrong"},
        )

    def _analyze_deep_qa(self, query, answer):
        """심화 QA 실패 → 내부 답변 유형별 분석."""
        inner = answer.get("answer")
        if not inner:
            return self._result(
                "knowledge_gap", 0.8,
                {"reason": "no_inner_answer"},
            )

        inner_type = inner.get("type")

        if inner_type == "definition":
            concept = inner.get("concept")
            kb_facts = self.jarvis.knowledge.query_facts(
                subject=concept
            )
            if not kb_facts:
                return self._result(
                    "knowledge_gap", 0.9,
                    {"reason": "no_kb_facts_for_concept",
                     "concept": concept},
                )
            return self._result(
                "fact_error", 0.6,
                {"reason": "definition_wrong", "concept": concept},
            )

        if inner_type == "causal":
            return self._analyze_causal_answer(query, inner)

        if inner_type == "multi_hop":
            return self._analyze_multi_hop(query, inner)

        if inner_type == "general":
            return self._analyze_knowledge_answer(query, inner)

        if inner_type == "comparison":
            return self._result(
                "reasoning_error", 0.6,
                {"reason": "comparison_wrong"},
            )

        if inner_type == "procedural":
            return self._result(
                "reasoning_error", 0.6,
                {"reason": "procedural_wrong"},
            )

        return self._result(
            "unknown", 0.5,
            {"inner_type": inner_type},
        )

    # ============================================================
    # 결과 생성
    # ============================================================

    def _result(self, cause_type, confidence, evidence):
        result = {
            "cause_type": cause_type,
            "confidence": round(float(confidence), 3),
            "evidence": evidence,
            "timestamp": int(time.time()),
        }
        self.analysis_log.append(result)
        return result

    # ============================================================
    # 통계
    # ============================================================

    def stats(self):
        total = len(self.analysis_log)
        if total == 0:
            return {
                "total_analyses": 0,
                "by_cause": {},
                "recent": None,
            }
        by_cause = {}
        for a in self.analysis_log:
            t = a["cause_type"]
            by_cause[t] = by_cause.get(t, 0) + 1
        return {
            "total_analyses": total,
            "by_cause": by_cause,
            "recent": self.analysis_log[-1],
        }