"""Question answering — 가설 기반 질문 처리.

기존(하드코딩): 질문 유형 키워드 ("뭐야", "왜", "어떻게" 등), stopwords 리스트
신규(가설): "단어 W는 질문 유형 T의 표지" 가설 → 예측 → 검증 → 수정
"""
import re

from .hypothesis import (
    HypothesisStore, LearningLoop, Predictor, Verifier,
    DirectBlameAssigner, Repairer,
)


class QuestionTypePredictor(Predictor):
    """가설 "단어 W는 질문 유형 T의 표지"를 질문에 적용."""

    def predict(self, hypothesis, input_data):
        text = input_data.get("text", "")
        if not text:
            return None
        word = hypothesis.content.get("word")
        if not word or word not in text:
            return None
        return {
            "word": word,
            "question_type": hypothesis.content.get("question_type"),
            "applies": True,
        }


class QuestionTypeVerifier(Verifier):
    """예측 검증."""

    def verify(self, prediction, observation):
        obs_type = observation.get("type")
        if obs_type == "user_correction":
            return {
                "correct": (
                    observation.get("question_type")
                    == prediction.get("question_type")
                ),
                "evidence": {
                    "expected": observation.get("question_type"),
                    "got": prediction.get("question_type"),
                },
            }
        return {"correct": True, "evidence": None}


class QuestionTypeRepairer(Repairer):
    """실패한 가설 수정."""

    def repair(self, culprit, failure_context):
        obs = failure_context.get("observation", {})
        obs_type = obs.get("type")
        actions = []
        if obs_type == "user_correction":
            expected = obs.get("question_type")
            word = culprit.content.get("word")
            if expected and expected != culprit.content.get("question_type"):
                actions.append({
                    "action": "retire",
                    "reason": f"user correction: '{word}' is {expected}",
                })
                actions.append({
                    "action": "spawn",
                    "new_hypotheses": [{
                        "kind": "question_type",
                        "content": {
                            "word": word,
                            "question_type": expected,
                        },
                    }],
                    "reason": f"new question_type for '{word}'",
                })
        return actions


class QuestionAnswerer:
    """가설 기반 심화 QA."""

    def __init__(self, knowledge, graph, inference, causal=None,
                 multi_hop=None, analogy=None,
                 morphology=None, hypothesis_store=None, **kwargs):
        self.knowledge = knowledge
        self.graph = graph
        self.inference = inference
        self.causal = causal
        self.multi_hop = multi_hop
        self.analogy = analogy
        self.morphology = morphology
        self.store = hypothesis_store or HypothesisStore("hypotheses.db")
        self._owns_store = hypothesis_store is None
        self.loop = LearningLoop(
            self.store,
            QuestionTypePredictor(),
            QuestionTypeVerifier(),
            DirectBlameAssigner(),
            QuestionTypeRepairer(),
        )
        self.qa_log = []
        self._init_seed_hypotheses()

    def _init_seed_hypotheses(self):
        """씨앗 가설 초기화 (사용자 정정으로 수정 가능)."""
        seed = {
            "뭐야": "definition",
            "무엇": "definition",
            "뭔가": "definition",
            "정의": "definition",
            "왜": "causal",
            "원인": "causal",
            "때문": "causal",
            "어떻게": "procedural",
            "방법": "procedural",
            "과정": "procedural",
            "언제": "temporal",
            "시간": "temporal",
            "과거": "temporal",
            "미래": "temporal",
            "어디": "spatial",
            "장소": "spatial",
            "위치": "spatial",
            "누구": "who",
            "누가": "who",
            "비교": "comparison",
            "차이": "comparison",
            "다른": "comparison",
            "같은": "comparison",
            "몇": "quantity",
            "얼마": "quantity",
            "수량": "quantity",
        }
        for word, qtype in seed.items():
            existing = self.store.find_matching(
                kind="question_type",
                predicate=lambda c, w=word: c.get("word") == w,
                status=None,
            )
            if existing:
                continue
            self.store.add_hypothesis(
                kind="question_type",
                content={"word": word, "question_type": qtype},
                created_from={"source": "seed_hypothesis"},
            )

    def _get_active_markers(self):
        return self.store.find_matching(
            kind="question_type",
            predicate=lambda c: bool(c.get("word")),
            status="active",
        )

    def classify_question(self, query):
        """질문 유형 분류 (가설 기반)."""
        q = query.strip()
        markers = self._get_active_markers()
        matched = []
        for h in markers:
            word = h.content.get("word")
            if word and word in q:
                matched.append(h)

        if matched:
            matched.sort(
                key=lambda h: -len(h.content.get("word", ""))
            )
            hyp = matched[0]
            records = self.loop.predict([hyp], {"text": q})
            self.loop.observe(
                records,
                {"type": "self_consistency"},
                source="self_consistency",
            )
            return hyp.content.get("question_type")

        if "?" in q:
            return "general"
        return "statement"

    def _extract_concepts(self, query):
        """질문에서 개념 추출 (형태소 기반)."""
        words = re.findall(r"[가-힣A-Za-z]{2,}", query)
        marker_words = {
            h.content.get("word")
            for h in self._get_active_markers()
            if h.content.get("word")
        }
        concepts = []
        for w in words:
            if w in marker_words:
                continue
            if self.morphology is not None:
                stem, _ = self.morphology.strip(w)
                if stem and len(stem) >= 2:
                    concepts.append(stem)
            else:
                concepts.append(w)
        return concepts

    def answer(self, query):
        qtype = self.classify_question(query)
        result = {"question_type": qtype, "answer": None}

        if qtype == "definition":
            result["answer"] = self._answer_definition(query)
        elif qtype == "causal":
            result["answer"] = self._answer_causal(query)
        elif qtype == "comparison":
            result["answer"] = self._answer_comparison(query)
        elif qtype == "procedural":
            result["answer"] = self._answer_procedural(query)
        else:
            result["answer"] = self._answer_general(query)

        self.qa_log.append(result)
        return result

    def _answer_definition(self, query):
        concepts = self._extract_concepts(query)
        if not concepts:
            return None
        concept = concepts[0]
        facts = self.knowledge.query_facts(subject=concept)
        if facts:
            return {
                "type": "definition",
                "concept": concept,
                "facts": [
                    {"predicate": f["predicate"], "object": f["object"]}
                    for f in facts[:3]
                ],
            }
        return None

    def _answer_causal(self, query):
        concepts = self._extract_concepts(query)
        if not concepts or not self.causal:
            return None
        for c in concepts:
            causes = self.causal.get_causes(c)
            if causes:
                return {
                    "type": "causal",
                    "effect": c,
                    "causes": [
                        {"cause": x["cause"], "strength": x["strength"]}
                        for x in causes[:3]
                    ],
                }
        return None

    def _answer_comparison(self, query):
        concepts = self._extract_concepts(query)
        if len(concepts) < 2:
            return None
        a, b = concepts[0], concepts[1]
        facts_a = self.knowledge.query_facts(subject=a)
        facts_b = self.knowledge.query_facts(subject=b)
        objs_a = {f["object"] for f in facts_a}
        objs_b = {f["object"] for f in facts_b}
        common = objs_a & objs_b
        diff_a = objs_a - objs_b
        diff_b = objs_b - objs_a
        anc_a = {c for c, _ in self.graph.get_ancestors(a)}
        anc_b = {c for c, _ in self.graph.get_ancestors(b)}
        common_anc = anc_a & anc_b
        return {
            "type": "comparison",
            "a": a, "b": b,
            "common_properties": list(common)[:5],
            "only_a": list(diff_a)[:5],
            "only_b": list(diff_b)[:5],
            "common_ancestors": list(common_anc)[:5],
        }

    def _answer_procedural(self, query):
        concepts = self._extract_concepts(query)
        if not concepts:
            return None
        if self.causal:
            chain = self.causal.trace_chain(concepts[0], max_depth=4)
            if chain:
                return {
                    "type": "procedural",
                    "start": concepts[0],
                    "steps": [c["effect"] for c in chain[:5]],
                }
        return None

    def _answer_general(self, query):
        concepts = self._extract_concepts(query)
        if not concepts:
            return None
        if len(concepts) >= 2 and self.multi_hop:
            paths = self.multi_hop.reason(
                concepts[0], concepts[1], max_hops=3
            )
            if paths:
                return {"type": "multi_hop", "paths": paths[:2]}
        facts = self.knowledge.query_facts(subject=concepts[0])
        if facts:
            return {
                "type": "general",
                "concept": concepts[0],
                "facts": [
                    {"predicate": f["predicate"], "object": f["object"]}
                    for f in facts[:3]
                ],
            }
        return None

    def correct(self, query, question_type):
        """사용자 정정: 이 질문은 question_type이다."""
        markers = self._get_active_markers()
        matched = []
        for h in markers:
            word = h.content.get("word")
            if word and word in query:
                matched.append(h)
        if matched:
            records = self.loop.predict(matched, {"text": query})
            self.loop.observe(
                records,
                {
                    "type": "user_correction",
                    "question_type": question_type,
                },
                source="user_correction",
            )
        return {"corrected": True}

    def stats(self):
        from collections import Counter
        types = Counter(r["question_type"] for r in self.qa_log)
        hyps = self.store.find_hypotheses(kind="question_type")
        return {
            "total_questions": len(self.qa_log),
            "by_type": dict(types),
            "total_hypotheses": len(hyps),
            "active": sum(1 for h in hyps if h.status == "active"),
        }

    def close(self):
        if self._owns_store:
            self.store.close()