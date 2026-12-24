"""Wisdom — 가설 기반 경험 판단.

기존(하드코딩): 키워드 매칭("고마", "좋아", "아니", "틀려")으로 교훈 추출
신규(가설): 구조적 관련성(개념 일치·그래프 연결)으로만 판단
"""
import re
import time

from .hypothesis import (
    HypothesisStore, LearningLoop, Predictor, Verifier,
    DirectBlameAssigner, Repairer,
)


class WisdomPredictor(Predictor):
    """가설 "개념 C는 조언 관련"을 질문에 적용."""

    def predict(self, hypothesis, input_data):
        question = input_data.get("question", "")
        if not question:
            return None
        concept = hypothesis.content.get("concept")
        if not concept or concept not in question:
            return None
        return {
            "concept": concept,
            "advice_relevant": True,
            "applies": True,
        }


class WisdomVerifier(Verifier):
    """예측 검증."""

    def verify(self, prediction, observation):
        obs_type = observation.get("type")
        if obs_type == "user_correction":
            return {
                "correct": bool(observation.get("relevant", False)),
                "evidence": {"note": "user correction"},
            }
        return {"correct": True, "evidence": None}


class WisdomRepairer(Repairer):
    """실패한 가설 수정."""

    def repair(self, culprit, failure_context):
        obs = failure_context.get("observation", {})
        obs_type = obs.get("type")
        actions = []
        if obs_type == "user_correction" and not obs.get("relevant", False):
            actions.append({
                "action": "retire",
                "reason": "user correction: not relevant",
            })
        return actions


class WisdomEngine:
    """가설 기반 지혜 엔진."""

    def __init__(self, knowledge, episodic, metacognition, values=None,
                 morphology=None, hypothesis_store=None, **kwargs):
        self.knowledge = knowledge
        self.episodic = episodic
        self.metacognition = metacognition
        self.values = values
        self.morphology = morphology
        self.store = hypothesis_store or HypothesisStore("hypotheses.db")
        self._owns_store = hypothesis_store is None
        self.loop = LearningLoop(
            self.store,
            WisdomPredictor(),
            WisdomVerifier(),
            DirectBlameAssigner(),
            WisdomRepairer(),
        )
        self.wisdom_log = []

    def _extract_concepts(self, text):
        words = re.findall(r"[가-힣A-Za-z]{2,}", text)
        concepts = []
        for w in words:
            if self.morphology is not None:
                stem, _ = self.morphology.strip(w)
                if stem and len(stem) >= 2:
                    concepts.append(stem)
            else:
                concepts.append(w)
        return concepts

    def _are_connected(self, a, b):
        """그래프에서 두 개념이 연결되어 있는가."""
        if a == b:
            return True
        facts_a = self.knowledge.query_facts(subject=a)
        facts_b = self.knowledge.query_facts(subject=b)
        objs_a = {f["object"] for f in facts_a}
        objs_b = {f["object"] for f in facts_b}
        if objs_a & objs_b:
            return True
        if b in objs_a or a in objs_b:
            return True
        return False

    def _find_related_episodes(self, question):
        """구조적 관련 에피소드: 개념 일치 또는 그래프 연결."""
        concepts = self._extract_concepts(question)
        if not concepts:
            return []
        episodes = self.episodic.recall_recent(limit=50)
        related = []
        for ep in episodes:
            user_text = ep.get("user_text", "")
            ep_concepts = self._extract_concepts(user_text)
            if set(concepts) & set(ep_concepts):
                related.append(ep)
                continue
            for c in concepts:
                for ec in ep_concepts:
                    if self._are_connected(c, ec):
                        related.append(ep)
                        break
                else:
                    continue
                break
        return related[:5]

    def _find_related_facts(self, question):
        concepts = self._extract_concepts(question)
        facts = []
        for c in concepts:
            found = self.knowledge.query_facts(subject=c)
            facts.extend(found)
        return facts[:10]

    def advise(self, question):
        related_episodes = self._find_related_episodes(question)
        related_facts = self._find_related_facts(question)

        value_check = None
        if self.values:
            value_check = self.values.evaluate_action(question)

        advice_parts = []
        if related_facts:
            advice_parts.append(
                f"관련 사실이 {len(related_facts)}개 있어."
            )
        if related_episodes:
            advice_parts.append(
                f"비슷한 경험이 {len(related_episodes)}번 있었어."
            )
        if value_check and value_check["verdict"] == "against_values":
            advice_parts.append("하지만 가치관에 어긋나.")
        elif value_check and value_check["verdict"] == "aligned_with_values":
            advice_parts.append("그리고 가치관에 부합해.")

        confidence = 0.5
        if related_facts and related_episodes:
            confidence = 0.8
        elif related_facts or related_episodes:
            confidence = 0.6

        wisdom = {
            "question": question,
            "advice": (
                " ".join(advice_parts) if advice_parts else "잘 모르겠어."
            ),
            "confidence": confidence,
            "related_facts": len(related_facts),
            "related_episodes": len(related_episodes),
            "value_check": value_check,
            "timestamp": int(time.time()),
        }
        self.wisdom_log.append(wisdom)
        return wisdom

    def reflect_on_experience(self, episode_id):
        episodes = self.episodic.recall_recent(limit=100)
        target = None
        for ep in episodes:
            if ep.get("id") == episode_id:
                target = ep
                break
        if not target:
            return None
        return {
            "episode": target,
            "lesson": self._extract_lesson(target),
            "timestamp": int(time.time()),
        }

    def _extract_lesson(self, episode):
        """경험에서 교훈 추출 (구조적)."""
        user_text = episode.get("user_text", "")
        if "?" in user_text:
            return "질문에 답하는 경험"
        return "일반 대화 경험"

    def get_common_lessons(self, limit=5):
        from collections import Counter
        lessons = Counter()
        for ep in self.episodic.recall_recent(limit=100):
            lessons[self._extract_lesson(ep)] += 1
        return [
            {"lesson": l, "count": c}
            for l, c in lessons.most_common(limit)
        ]

    def correct(self, question, relevant):
        """사용자 정정: 이 조언은 관련 있다/없다."""
        concepts = self._extract_concepts(question)
        if not concepts:
            return {"corrected": False}
        hyps = self.store.find_matching(
            kind="wisdom_relevance",
            predicate=lambda c, cn=concepts[0]: c.get("concept") == cn,
            status="active",
        )
        if not hyps:
            hyp = self.store.add_hypothesis(
                kind="wisdom_relevance",
                content={"concept": concepts[0]},
                created_from={"source": "user_correction"},
            )
            hyps = [hyp]
        records = self.loop.predict(hyps, {"question": question})
        self.loop.observe(
            records,
            {"type": "user_correction", "relevant": relevant},
            source="user_correction",
        )
        return {"corrected": True}

    def stats(self):
        hyps = self.store.find_hypotheses(kind="wisdom_relevance")
        return {
            "total_advice": len(self.wisdom_log),
            "total_hypotheses": len(hyps),
            "active": sum(1 for h in hyps if h.status == "active"),
            "recent": self.wisdom_log[-1] if self.wisdom_log else None,
        }

    def close(self):
        if self._owns_store:
            self.store.close()