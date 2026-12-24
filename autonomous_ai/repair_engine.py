"""Repair engine — 실패한 지식(가설 + KB 사실)을 분석하고 실질적으로 수정.

껍데기 탈출 2단계 + 5단계(원인 분석 기반) + 올바른 사실 찾기.

문제:
- 기존 Repairer는 retire/suspect만 함
- 낮은 신뢰도 사실을 더 낮추기만 함
- 올바른 사실을 찾지 않음

해결:
- 답변 실패 시 관련 KB 사실/인과/QA 신뢰도 조정
- fact_error 시 웹 학습으로 올바른 사실 찾기 시도
- 가설 실패 시 관찰/KB 근거로 새 가설 생성
- 5단계: BlameAnalyzer의 원인 분석 결과를 사용해 원인별 수정 전략 적용
"""
import time


class RepairEngine:
    """실패한 지식을 분석하고 실질적으로 수정."""

    def __init__(self, jarvis_ref, blame_analyzer=None):
        self.jarvis = jarvis_ref
        self.blame_analyzer = blame_analyzer
        self.repair_log = []

    # ============================================================
    # 답변 실패 → KB 수정
    # ============================================================

    def repair_answer_failure(self, query, answer, verification):
        if not answer:
            return {"repaired": [], "reason": "no_answer"}

        answer_type = answer.get("type")

        if answer_type == "answer":
            return self._repair_knowledge_answer(answer, verification)
        if answer_type == "causal":
            return self._repair_causal_answer(answer, verification)
        if answer_type == "qa_answer":
            return self._repair_qa_answer(answer, verification)
        if answer_type == "multi_hop":
            return self._repair_multi_hop(answer, verification)
        if answer_type == "deep_qa":
            return self._repair
                def _repair_deep_qa(self, answer, verification):
        """심화 QA 실패 → 내부 답변 유형별 수정."""
        inner = answer.get("answer")
        if not inner:
            return {"repaired": [], "reason": "no_inner"}

        inner_type = inner.get("type")
        if inner_type == "definition":
            concept = inner.get("concept")
            self.jarvis.knowledge.conn.execute(
                """UPDATE facts SET confidence = confidence * 0.7
                   WHERE subject = ? AND predicate = 'is'""",
                (concept,),
            )
            self.jarvis.knowledge.conn.commit()
            return {
                "repaired": [{
                    "action": "lower_definition_confidence",
                    "concept": concept,
                }],
                "count": 1,
                "reason": "deep_qa_definition_failure",
            }
        if inner_type == "causal":
            return self._repair_causal_answer(inner, verification)
        if inner_type == "multi_hop":
            return self._repair_multi_hop(inner, verification)
        if inner_type == "general":
            return self._repair_knowledge_answer(inner, verification)

        return {"repaired": [], "reason": f"no_repair_for_deep_qa_{inner_type}"}

    # ============================================================
    # 가설 실패 → 새 가설 생성
    # ============================================================

    def repair_hypothesis_failure(self, hypothesis, failure_context):
        kind = hypothesis.kind
        content = hypothesis.content
        observation = failure_context.get("observation", {})
        obs_type = observation.get("type")

        if obs_type == "user_correction":
            return self._repair_from_user_correction(
                hypothesis, observation
            )

        if obs_type in ("fact_check", "structural_check", "search_result"):
            return self._repair_from_observation(
                hypothesis, observation
            )

        return {"spawned": [], "reason": f"no_repair_for_{obs_type}"}

    def _repair_from_user_correction(self, hypothesis, observation):
        spawned = []
        kind = hypothesis.kind
        content = hypothesis.content

        expected = None
        for key in ("polarity", "relation", "question_type", "response_type",
                    "level", "weight", "success", "is_concept", "is_word",
                    "is_character", "is_topic", "is_key", "is_theme",
                    "is_question", "is_correction", "is_trigger", "valid",
                    "in_group", "in_category", "holds", "correct",
                    "relevant"):
            if key in observation:
                expected = observation[key]
                break

        if expected is None:
            return {"spawned": [], "reason": "no_expected_value"}

        new_content = dict(content)
        for key in ("polarity", "relation", "question_type", "response_type",
                    "level", "weight", "is_concept", "is_word",
                    "is_character", "is_topic", "is_key", "is_theme",
                    "is_question", "is_correction", "is_trigger", "valid",
                    "in_group", "in_category", "holds", "correct",
                    "relevant"):
            if key in observation:
                new_content[key] = expected
                break

        if new_content == content:
            return {"spawned": [], "reason": "no_change"}

        new_hyp = self.jarvis.hypothesis_store.add_hypothesis(
            kind=kind,
            content=new_content,
            created_from={
                "source": "repair_from_user_correction",
                "from_hypothesis": hypothesis.id,
                "reason": "user correction",
            },
        )
        spawned.append({
            "kind": kind,
            "new_hypothesis_id": new_hyp.id,
            "content": new_content,
        })
        return {"spawned": spawned, "count": len(spawned)}

    def _repair_from_observation(self, hypothesis, observation):
        """관찰 실패 → 새 가설 생성.

        추측적 반대 가설 생성 금지.
        KB에 실제로 있는 사실만 가설로 채택.
        """
        spawned = []
        kind = hypothesis.kind
        content = hypothesis.content

        evidence = observation.get("evidence", {})
        if not evidence:
            return {"spawned": [], "reason": "no_evidence"}

        if kind == "fact_hypothesis":
            subject = content.get("subject")
            predicate = content.get("predicate")
            obj = content.get("object")
            if subject and predicate and obj:
                kb_facts = self.jarvis.knowledge.query_facts(
                    subject=subject, predicate=predicate, obj=obj
                )
                if kb_facts:
                    return {"spawned": [], "reason": "fact_exists"}
                # 반대 predicate로 추측하지 않음.
                # 대신 웹 학습으로 실제 사실 확인 시도
                try:
                    r = self.jarvis.web_learner.learn_from_query(
                        f"{subject} {obj}", max_sources=2
                    )
                    if r.get("facts", 0) > 0:
                        # 웹 학습으로 새 사실이 들어왔으면 확인
                        kb_facts2 = self.jarvis.knowledge.query_facts(
                            subject=subject, predicate=predicate, obj=obj
                        )
                        if kb_facts2:
                            return {
                                "spawned": [],
                                "reason": "confirmed_via_web",
                                "web_facts": r["facts"],
                            }
                except Exception:
                    pass

        elif kind == "causal_hypothesis":
            cause = content.get("cause")
            effect = content.get("effect")
            if cause and effect:
                effects = self.jarvis.causal.get_effects(cause)
                if not any(e["effect"] == effect for e in effects):
                    # 반대 방향 추측 금지. 웹 학습으로 확인 시도
                    try:
                        r = self.jarvis.web_learner.learn_from_query(
                            f"{cause} {effect}", max_sources=2
                        )
                        if r.get("facts", 0) > 0:
                            return {
                                "spawned": [],
                                "reason": "web_learning_attempted",
                                "web_facts": r["facts"],
                            }
                    except Exception:
                        pass

        return {"spawned": spawned, "count": len(spawned)}

    # ============================================================
    # 통합 진입점 (5단계: 원인 분석 기반)
    # ============================================================

    def repair(self, query, answer, verification):
        if verification.get("correct", True):
            return {"repaired": [], "reason": "no_failure"}

        blame = None
        if self.blame_analyzer is not None:
            try:
                blame = self.blame_analyzer.analyze_answer_failure(
                    query, answer, verification
                )
            except Exception as e:
                blame = {
                    "cause_type": "unknown",
                    "confidence": 0.0,
                    "evidence": {"error": str(e)},
                }

        if blame is not None:
            cause_type = blame.get("cause_type", "unknown")
            kb_result = self._repair_by_cause(
                cause_type, query, answer, verification, blame
            )
        else:
            kb_result = self.repair_answer_failure(
                query, answer, verification
            )

        hyp_result = self._repair_related_hypotheses(
            query, answer, verification
        )

        result = {
            "timestamp": int(time.time()),
            "query": query[:100],
            "answer_type": answer.get("type") if answer else None,
            "blame": blame,
            "kb_repaired": kb_result.get("repaired", []),
            "hypotheses_spawned": hyp_result.get("spawned", []),
            "total_repairs": (
                len(kb_result.get("repaired", []))
                + len(hyp_result.get("spawned", []))
            ),
        }
        self.repair_log.append(result)
        return result

    def _repair_by_cause(self, cause_type, query, answer,
                         verification, blame):
        if cause_type == "fact_error":
            return self._repair_fact_error(
                query, answer, verification, blame
            )
        if cause_type == "reasoning_error":
            return self._repair_reasoning_error(
                query, answer, verification, blame
            )
        if cause_type == "retrieval_error":
            return self._repair_retrieval_error(
                query, answer, verification, blame
            )
        if cause_type == "knowledge_gap":
            return self._repair_knowledge_gap(
                query, answer, verification, blame
            )
        if cause_type == "rule_error":
            return self._repair_rule_error(
                query, answer, verification, blame
            )
        return self.repair_answer_failure(query, answer, verification)

    def _repair_fact_error(self, query, answer, verification, blame):
        """사실 오류 → KB 신뢰도 조정 + 웹 학습으로 올바른 사실 찾기."""
        kb_result = self.repair_answer_failure(
            query, answer, verification
        )

        # 웹 학습으로 올바른 사실 찾기 시도
        try:
            r = self.jarvis.web_learner.learn_from_query(
                query, max_sources=3
            )
            if r.get("facts", 0) > 0:
                kb_result["repaired"].append({
                    "action": "web_learn_for_fact_error",
                    "facts": r["facts"],
                    "sources": r["sources"],
                })
                # 새로 들어온 사실 교차 검증
                try:
                    verify_r = self.jarvis.fact_cross_verifier.verify_low_confidence_facts(
                        limit=5
                    )
                    kb_result["repaired"].append({
                        "action": "cross_verify_after_web_learn",
                        "verified": verify_r.get("verified_count", 0),
                    })
                except Exception:
                    pass
        except Exception:
            pass

        return kb_result

    def _repair_reasoning_error(self, query, answer, verification, blame):
        kb_result = self.repair_answer_failure(
            query, answer, verification
        )
        try:
            strategy = self.jarvis._get_answer_strategy(
                answer.get("type", "general")
            )
            hyps = self.jarvis.hypothesis_store.find_matching(
                kind="reasoning_strategy",
                predicate=lambda c, s=strategy: c.get("strategy") == s,
                status="active",
            )
            for h in hyps[:2]:
                self.jarvis.hypothesis_store.update_status(
                    h.id, "suspect"
                )
                self.jarvis.hypothesis_store.record_repair(
                    h.id, "suspect", h.content, None,
                    f"reasoning error: {blame.get('evidence', {})}",
                )
                kb_result["repaired"].append({
                    "action": "suspect_reasoning_strategy",
                    "strategy": strategy,
                    "hypothesis_id": h.id,
                })
        except Exception:
            pass
        return kb_result

    def _repair_retrieval_error(self, query, answer, verification, blame):
        kb_result = {"repaired": [], "reason": "retrieval_error"}
        try:
            r = self.jarvis.web_learner.learn_from_query(
                query, max_sources=2
            )
            kb_result["repaired"].append({
                "action": "web_search_retry",
                "facts": r.get("facts", 0),
            })
        except Exception:
            pass
        return kb_result

    def _repair_knowledge_gap(self, query, answer, verification, blame):
        kb_result = {"repaired": [], "reason": "knowledge_gap"}
        try:
            r = self.jarvis.web_learner.learn_from_query(
                query, max_sources=3
            )
            kb_result["repaired"].append({
                "action": "web_learn_for_gap",
                "facts": r.get("facts", 0),
                "sources": r.get("sources", 0),
            })
        except Exception:
            pass
        return kb_result

    def _repair_rule_error(self, query, answer, verification, blame):
        kb_result = self.repair_answer_failure(
            query, answer, verification
        )
        if answer.get("type") == "metaphor":
            try:
                concept = answer.get("concept")
                hyps = self.jarvis.hypothesis_store.find_matching(
                    kind="metaphor_mapping",
                    predicate=lambda c, cn=concept: c.get("source") == cn,
                    status="active",
                )
                for h in hyps[:2]:
                    self.jarvis.hypothesis_store.update_status(
                        h.id, "suspect"
                    )
                    self.jarvis.hypothesis_store.record_repair(
                        h.id, "suspect", h.content, None,
                        "metaphor rule error",
                    )
                    kb_result["repaired"].append({
                        "action": "suspect_metaphor",
                        "concept": concept,
                        "hypothesis_id": h.id,
                    })
            except Exception:
                pass
        return kb_result

    def _repair_related_hypotheses(self, query, answer, verification):
        if not answer:
            return {"spawned": []}

        answer_type = answer.get("type")
        spawned = []

        kind_map = {
            "answer": ["fact_hypothesis"],
            "causal": ["causal_hypothesis"],
            "qa_answer": ["question_type"],
            "deep_qa": ["question_type"],
            "metaphor": ["metaphor_mapping"],
            "world": ["physical_property", "physical_cause"],
        }
        kinds = kind_map.get(answer_type, [])
        if not kinds:
            return {"spawned": []}

        for kind in kinds:
            hyps = self.jarvis.hypothesis_store.find_hypotheses(
                kind=kind, status="active"
            )
            for h in hyps[:3]:
                preds = self.jarvis.hypothesis_store.get_predictions(
                    h.id, limit=3
                )
                if not preds:
                    continue
                all_failed = True
                for p in preds:
                    verdicts = self.jarvis.hypothesis_store.get_verdicts(
                        p["id"]
                    )
                    if any(v["correct"] for v in verdicts):
                        all_failed = False
                        break
                if all_failed:
                    self.jarvis.hypothesis_store.update_status(
                        h.id, "suspect"
                    )
                    self.jarvis.hypothesis_store.record_repair(
                        h.id, "suspect", h.content, None,
                        "answer failure: all recent predictions failed",
                    )
                    spawned.append({
                        "kind": kind,
                        "hypothesis_id": h.id,
                        "action": "suspect",
                    })

        return {"spawned": spawned}

    # ============================================================
    # 통계
    # ============================================================

    def stats(self):
        total = len(self.repair_log)
        if total == 0:
            return {
                "total_repairs": 0,
                "total_kb_repairs": 0,
                "total_hypotheses_spawned": 0,
                "by_cause": {},
                "recent": None,
            }

        kb_total = sum(
            len(r.get("kb_repaired", [])) for r in self.repair_log
        )
        hyp_total = sum(
            len(r.get("hypotheses_spawned", [])) for r in self.repair_log
        )
        by_cause = {}
        for r in self.repair_log:
            blame = r.get("blame")
            if blame:
                t = blame.get("cause_type", "unknown")
                by_cause[t] = by_cause.get(t, 0) + 1

        return {
            "total_repairs": total,
            "total_kb_repairs": kb_total,
            "total_hypotheses_spawned": hyp_total,
            "by_cause": by_cause,
            "recent": self.repair_log[-1],
        }
        