"""Rule-based NLG — 가설 기반 문장 생성.

기존(하드코딩): 문장 템플릿 ("{subject}은 {obj}이다." 등)
신규(가설):
- copula 가설 (active_learner에서 학습) → 서술 표현
- response_pattern 가설 → 메타 메시지
"""
from .hypothesis import HypothesisStore


class RuleBasedNLG:
    """가설 기반 NLG."""

    SEED_RESPONSE_PATTERNS = {
        "unknown": "{query}에 대해 아직 배우지 못했어. 알려줄래?",
        "empty": "",
        "clarify": "{concept}에 대해 잘 모르겠어. 조금 더 알려줄래?",
        "answer_fallback": "관련 정보를 찾았어.",
    }

    def __init__(self, morphology=None, hypothesis_store=None):
        self.morphology = morphology
        self.store = hypothesis_store or HypothesisStore("hypotheses.db")
        self._owns_store = hypothesis_store is None
        self._init_seed_patterns()

    def _init_seed_patterns(self):
        for answer_type, template in self.SEED_RESPONSE_PATTERNS.items():
            existing = self.store.find_matching(
                kind="response_pattern",
                predicate=lambda c, t=answer_type: c.get("answer_type") == t,
                status=None,
            )
            if existing:
                continue
            self.store.add_hypothesis(
                kind="response_pattern",
                content={
                    "answer_type": answer_type,
                    "template": template,
                },
                created_from={"source": "seed_hypothesis"},
            )

    def _get_copula(self, relation):
        hyps = self.store.find_matching(
            kind="copula",
            predicate=lambda c, r=relation: c.get("relation") == r,
            status="active",
        )
        if hyps:
            return hyps[0].content.get("word")
        return None

    def _get_response_template(self, answer_type):
        hyps = self.store.find_matching(
            kind="response_pattern",
            predicate=lambda c, t=answer_type: c.get("answer_type") == t,
            status="active",
        )
        if hyps:
            return hyps[0].content.get("template")
        return None

    def fact_to_sentence(self, subject, predicate, obj):
        copula = self._get_copula(predicate)
        if copula is None:
            return f"{subject} {predicate} {obj}"
        return f"{subject} {obj} {copula}"

    def facts_to_paragraph(self, facts, max_facts=5):
        if not facts:
            return ""
        sentences = []
        for f in facts[:max_facts]:
            sentences.append(self.fact_to_sentence(
                f["subject"], f["predicate"], f["object"]
            ))
        return " ".join(sentences)

    def inference_to_sentence(self, subject, obj, reason):
        copula = self._get_copula("is")
        if copula is None:
            return f"{subject} {obj} (추론: {reason})"
        return f"{subject} {obj} {copula} (추론: {reason})"

    def answer_to_sentence(self, answer):
        if not answer:
            template = self._get_response_template("empty")
            return template or ""

        t = answer.get("type")
        if t == "qa_answer":
            pairs = answer.get("pairs", [])
            if pairs:
                return pairs[0]["answer"]
            return ""

        if t == "answer":
            parts = []
            facts = answer.get("facts", [])
            if facts:
                parts.append(self.facts_to_paragraph(facts, max_facts=3))
            for inf in answer.get("inferences", [])[:2]:
                parts.append(self.inference_to_sentence(
                    inf["subject"], inf["object"], inf.get("reason", "")
                ))
            for tr in answer.get("transfers", [])[:1]:
                copula = self._get_copula("has")
                if copula:
                    parts.append(
                        f"{tr['subject']} {tr['property']} {copula} "
                        f"({tr['source']})"
                    )
            result = " ".join(p for p in parts if p)
            if not result:
                template = self._get_response_template("answer_fallback")
                return template or ""
            return result

        if t == "unknown":
            template = self._get_response_template("unknown")
            if template:
                return template.format(query=answer.get("query", ""))
            return answer.get("query", "")

        if t == "empty":
            template = self._get_response_template("empty")
            return template or ""

        if t == "curious":
            return answer.get("text", "")

        return str(answer)

    def clarify_question(self, question_text, missing_concept):
        template = self._get_response_template("clarify")
        if template:
            return template.format(concept=missing_concept)
        return missing_concept

    def correct_response_pattern(self, answer_type, template):
        """사용자 정정: 이 응답 유형의 템플릿은 template이다."""
        hyps = self.store.find_matching(
            kind="response_pattern",
            predicate=lambda c, t=answer_type: c.get("answer_type") == t,
            status="active",
        )
        if hyps:
            hyp = hyps[0]
            self.store.update_content(
                hyp.id,
                {"answer_type": answer_type, "template": template},
            )
            self.store.record_repair(
                hyp.id, "replace", hyp.content,
                {"answer_type": answer_type, "template": template},
                "user correction",
            )
        else:
            self.store.add_hypothesis(
                kind="response_pattern",
                content={"answer_type": answer_type, "template": template},
                created_from={"source": "user_correction"},
            )
        return {"corrected": True}

    def stats(self):
        hyps = self.store.find_hypotheses(kind="response_pattern")
        return {
            "total_hypotheses": len(hyps),
            "active": sum(1 for h in hyps if h.status == "active"),
        }

    def close(self):
        if self._owns_store:
            self.store.close()