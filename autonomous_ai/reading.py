"""Reading — 가설 기반 독해.

기존(통계): 주제 = 최빈 단어
신규(가설): "개념 C는 이 글의 주제" 가설 → 예측 → 검증 → 수정

구조적 주제 판단 (통계 아님):
- 첫 문장에 등장하는 개념
- 제목(있으면)에 등장하는 개념
- 다른 개념과 가장 많이 연결된 개념 (그래프 상)
"""
import re
import time

from .hypothesis import (
    HypothesisStore, LearningLoop, Predictor, Verifier,
    DirectBlameAssigner, Repairer,
)


class TopicPredictor(Predictor):
    """가설 "개념 C는 이 글의 주제"를 입력에 적용."""

    def predict(self, hypothesis, input_data):
        text = input_data.get("text", "")
        if not text:
            return None
        concept = hypothesis.content.get("concept")
        if not concept:
            return None
        if concept not in text:
            return None
        return {
            "concept": concept,
            "is_topic": True,
            "applies": True,
        }


class TopicVerifier(Verifier):
    """예측 검증."""

    def verify(self, prediction, observation):
        obs_type = observation.get("type")
        if obs_type == "user_correction":
            return {
                "correct": bool(observation.get("is_topic", False)),
                "evidence": {"note": "user correction"},
            }
        if obs_type == "structural_check":
            return {
                "correct": bool(observation.get("is_topic", False)),
                "evidence": observation.get("evidence"),
            }
        return {"correct": True, "evidence": None}


class TopicRepairer(Repairer):
    """실패한 가설 수정."""

    def repair(self, culprit, failure_context):
        obs = failure_context.get("observation", {})
        obs_type = obs.get("type")
        actions = []

        if obs_type == "user_correction" and not obs.get("is_topic", False):
            actions.append({
                "action": "retire",
                "reason": "user correction: not a topic",
            })
        elif obs_type == "structural_check" and not obs.get("is_topic", False):
            actions.append({
                "action": "retire",
                "reason": "structural check failed",
            })

        return actions


class ReadingEngine:
    """가설 기반 독해 엔진."""

    def __init__(self, knowledge, graph, extractor, morphology, syntax,
                 causal=None, hypothesis_store=None, **kwargs):
        self.knowledge = knowledge
        self.graph = graph
        self.extractor = extractor
        self.morphology = morphology
        self.syntax = syntax
        self.causal = causal
        self.store = hypothesis_store or HypothesisStore("hypotheses.db")
        self._owns_store = hypothesis_store is None
        self.loop = LearningLoop(
            self.store,
            TopicPredictor(),
            TopicVerifier(),
            DirectBlameAssigner(),
            TopicRepairer(),
        )
        self.reading_log = []

    def read(self, text, source="reading"):
        """글 읽기: 문장별로 이해 + 지식 저장."""
        if not text:
            return {"sentences": 0, "facts": 0, "concepts": 0}

        sentences = self._split_sentences(text)
        facts_extracted = 0
        concepts_formed = 0

        for sent in sentences:
            facts = self.extractor.extract(sent)
            for subject, predicate, obj, conf in facts:
                self.knowledge.add_fact(
                    subject, predicate, obj,
                    source=source, confidence=conf,
                )
                facts_extracted += 1
                if predicate == "is":
                    self.graph.add_relation(
                        subject, "is-a", obj,
                        confidence=conf, source=source,
                    )

            words = re.findall(r"[가-힣A-Za-z]{2,}", sent)
            for w in words:
                if not self.knowledge.get_concept(w):
                    self.knowledge.add_concept(w, kind="entity")
                    concepts_formed += 1

        result = {
            "sentences": len(sentences),
            "facts": facts_extracted,
            "concepts": concepts_formed,
            "source": source,
            "timestamp": int(time.time()),
        }
        self.reading_log.append(result)
        return result

    def _split_sentences(self, text):
        text = re.sub(r"\s+", " ", text).strip()
        parts = re.split(r"(?<=[.!?])\s+", text)
        return [p.strip() for p in parts if len(p.strip()) >= 10]

    def _structural_topic_score(self, concept, sentences):
        """구조적 주제 점수 (통계 아님).

        - 첫 문장에 등장: +0.4
        - 그래프에서 다른 개념과 연결: +0.3
        - 인과 그래프에 등장: +0.3
        """
        score = 0.0
        reasons = []

        if sentences and concept in sentences[0]:
            score += 0.4
            reasons.append("first_sentence")

        parents = self.graph.get_parents(concept)
        children = self.graph.get_children(concept)
        if parents or children:
            score += 0.3
            reasons.append("graph_connected")

        if self.causal:
            effects = self.causal.get_effects(concept)
            causes = self.causal.get_causes(concept)
            if effects or causes:
                score += 0.3
                reasons.append("causal_connected")

        return round(min(1.0, score), 3), reasons

    def comprehend(self, text):
        """이해: 글의 주제와 핵심 파악 (구조적)."""
        sentences = self._split_sentences(text)
        if not sentences:
            return {"topic": None, "key_facts": [], "summary": ""}

        words = re.findall(r"[가-힣A-Za-z]{2,}", text)
        unique_words = list(dict.fromkeys(words))

        scored = []
        for w in unique_words:
            score, reasons = self._structural_topic_score(w, sentences)
            if score > 0:
                scored.append((score, w, reasons))

        scored.sort(key=lambda x: -x[0])
        topic = scored[0][1] if scored else (unique_words[0] if unique_words else None)

        if topic:
            hyps = self.store.find_matching(
                kind="topic",
                predicate=lambda c, t=topic: c.get("concept") == t,
                status=None,
            )
            if not hyps:
                hyp = self.store.add_hypothesis(
                    kind="topic",
                    content={"concept": topic},
                    created_from={"source": "structural_score"},
                )
                hyps = [hyp]
            records = self.loop.predict(hyps, {"text": text[:500]})
            self.loop.observe(
                records,
                {
                    "type": "structural_check",
                    "is_topic": True,
                    "evidence": {
                        "score": scored[0][0] if scored else 0,
                        "reasons": scored[0][2] if scored else [],
                    },
                },
                source="self_consistency",
            )

        key_facts = []
        for sent in sentences[:10]:
            facts = self.extractor.extract(sent)
            for s, p, o, c in facts:
                key_facts.append({"subject": s, "predicate": p, "object": o})

        return {
            "topic": topic,
            "key_facts": key_facts[:5],
            "summary": sentences[0] if sentences else "",
            "sentence_count": len(sentences),
            "topic_reasons": scored[0][2] if scored else [],
        }

    def read_file(self, path, source=None):
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        except OSError as e:
            return {"error": str(e)}
        src = source or f"file://{path}"
        return self.read(text, source=src)

    def correct(self, text, topic):
        """사용자 정정: 이 글의 주제는 topic이다."""
        hyps = self.store.find_matching(
            kind="topic",
            predicate=lambda c, t=topic: c.get("concept") == t,
            status="active",
        )
        if hyps:
            records = self.loop.predict(hyps, {"text": text[:500]})
            self.loop.observe(
                records,
                {"type": "user_correction", "is_topic": True},
                source="user_correction",
            )
        else:
            self.store.add_hypothesis(
                kind="topic",
                content={"concept": topic},
                created_from={"source": "user_correction"},
            )
        return {"corrected": True, "topic": topic}

    def stats(self):
        hyps = self.store.find_hypotheses(kind="topic")
        return {
            "total_readings": len(self.reading_log),
            "total_facts": sum(r["facts"] for r in self.reading_log),
            "total_hypotheses": len(hyps),
            "active": sum(1 for h in hyps if h.status == "active"),
            "recent": self.reading_log[-1] if self.reading_log else None,
        }

    def close(self):
        if self._owns_store:
            self.store.close()