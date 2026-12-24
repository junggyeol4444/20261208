"""Summarization — 가설 기반 요약.

기존(통계): 단어 빈도 스코어링, 첫 문장 보너스
신규(가설): "문장 S는 이 글의 핵심이다" 가설 → 예측 → 검증 → 수정

구조적 중요도 (통계 아님):
- 첫 문장 (구조적 위치)
- 마지막 문장 (구조적 위치)
- 인과 연결 문장 (causal 그래프에 등장하는 개념 포함)
- 다른 문장과 개념을 공유하는 문장 (그래프 연결)
"""
import re

from .hypothesis import (
    HypothesisStore, LearningLoop, Predictor, Verifier,
    DirectBlameAssigner, Repairer,
)


class SummaryPredictor(Predictor):
    """가설 "문장 S는 핵심"을 입력에 적용."""

    def predict(self, hypothesis, input_data):
        sentence = input_data.get("sentence", "")
        if not sentence:
            return None
        hyp_sentence = hypothesis.content.get("sentence")
        if hyp_sentence != sentence:
            return None
        return {
            "sentence": sentence,
            "is_key": True,
            "applies": True,
        }


class SummaryVerifier(Verifier):
    """예측 검증."""

    def verify(self, prediction, observation):
        obs_type = observation.get("type")
        if obs_type == "user_correction":
            return {
                "correct": bool(observation.get("is_key", False)),
                "evidence": {"note": "user correction"},
            }
        if obs_type == "structural_check":
            return {
                "correct": bool(observation.get("is_key", False)),
                "evidence": observation.get("evidence"),
            }
        return {"correct": True, "evidence": None}


class SummaryRepairer(Repairer):
    """실패한 가설 수정."""

    def repair(self, culprit, failure_context):
        obs = failure_context.get("observation", {})
        obs_type = obs.get("type")
        actions = []

        if obs_type == "user_correction" and not obs.get("is_key", False):
            actions.append({
                "action": "retire",
                "reason": "user correction: not a key sentence",
            })
        elif obs_type == "structural_check" and not obs.get("is_key", False):
            actions.append({
                "action": "retire",
                "reason": "structural check failed",
            })

        return actions


class Summarizer:
    """가설 기반 요약기."""

    def __init__(self, knowledge, nlg=None, causal=None,
                 hypothesis_store=None, **kwargs):
        self.knowledge = knowledge
        self.nlg = nlg
        self.causal = causal
        self.store = hypothesis_store or HypothesisStore("hypotheses.db")
        self._owns_store = hypothesis_store is None
        self.loop = LearningLoop(
            self.store,
            SummaryPredictor(),
            SummaryVerifier(),
            DirectBlameAssigner(),
            SummaryRepairer(),
        )
        self.summaries = []

    def _split_sentences(self, text):
        text = re.sub(r"\s+", " ", text).strip()
        parts = re.split(r"(?<=[.!?])\s+", text)
        return [p.strip() for p in parts if len(p.strip()) >= 10]

    def _structural_score(self, sentence, idx, total, all_sentences):
        """구조적 중요도 (통계 아님).

        - 첫 문장: +0.4
        - 마지막 문장: +0.3
        - 인과 그래프에 등장하는 개념 포함: +0.3
        - 다른 문장과 개념 공유: +0.2
        """
        score = 0.0
        reasons = []

        if idx == 0:
            score += 0.4
            reasons.append("first_sentence")
        if idx == total - 1:
            score += 0.3
            reasons.append("last_sentence")

        if self.causal:
            words = re.findall(r"[가-힣A-Za-z]{2,}", sentence)
            for w in words:
                effects = self.causal.get_effects(w)
                causes = self.causal.get_causes(w)
                if effects or causes:
                    score += 0.3
                    reasons.append(f"causal:{w}")
                    break

        sentence_words = set(re.findall(r"[가-힣A-Za-z]{2,}", sentence))
        for j, other in enumerate(all_sentences):
            if j == idx:
                continue
            other_words = set(re.findall(r"[가-힣A-Za-z]{2,}", other))
            shared = sentence_words & other_words
            if shared:
                score += 0.2
                reasons.append(f"shared_concept:{list(shared)[0]}")
                break

        return round(min(1.0, score), 3), reasons

    def summarize(self, text, max_sentences=3):
        """추출적 요약: 구조적으로 중요한 문장 선택."""
        sentences = self._split_sentences(text)
        if len(sentences) <= max_sentences:
            return {
                "summary": text,
                "original_sentences": len(sentences),
                "summary_sentences": len(sentences),
                "method": "passthrough",
            }

        scored = []
        for i, sent in enumerate(sentences):
            score, reasons = self._structural_score(
                sent, i, len(sentences), sentences
            )
            scored.append((score, i, sent, reasons))

        scored.sort(key=lambda x: -x[0])
        top = sorted(scored[:max_sentences], key=lambda x: x[1])

        summary = " ".join(s[2] for s in top)
        result = {
            "summary": summary,
            "original_sentences": len(sentences),
            "summary_sentences": len(top),
            "method": "structural",
            "selected": [
                {
                    "sentence": s[2],
                    "score": s[0],
                    "reasons": s[3],
                }
                for s in top
            ],
        }
        self.summaries.append(result)
        return result

    def summarize_facts(self, topic, max_facts=3):
        """사실 기반 요약."""
        facts = self.knowledge.query_facts(subject=topic)
        if not facts:
            return {"summary": f"'{topic}'에 대한 사실이 없어.", "facts": 0}

        sentences = []
        for f in facts[:max_facts]:
            if self.nlg:
                sentences.append(self.nlg.fact_to_sentence(
                    f["subject"], f["predicate"], f["object"]
                ))
            else:
                sentences.append(f"{f['subject']}는 {f['object']}이다.")

        return {
            "summary": " ".join(sentences),
            "facts": len(facts),
            "topic": topic,
        }

    def summarize_dialogue(self, turns, max_turns=3):
        """대화 요약 (구조적)."""
        if not turns:
            return {"summary": ""}
        recent = turns[-10:]
        topics = []
        seen = set()
        for t in recent:
            user = t.get("user", "")
            words = re.findall(r"[가-힣A-Za-z]{2,}", user)
            for w in words:
                if w not in seen:
                    seen.add(w)
                    topics.append(w)
                    if len(topics) >= 5:
                        break
            if len(topics) >= 5:
                break

        return {
            "summary": f"최근 대화 주제: {', '.join(topics)}",
            "topics": topics,
            "turn_count": len(turns),
        }

    def correct(self, sentence, is_key):
        """사용자 정정: 이 문장은 핵심이다/아니다."""
        hyps = self.store.find_matching(
            kind="key_sentence",
            predicate=lambda x, s=sentence: x.get("sentence") == s,
            status=None,
        )
        if not hyps:
            hyp = self.store.add_hypothesis(
                kind="key_sentence",
                content={"sentence": sentence},
                created_from={"source": "user_correction"},
            )
            hyps = [hyp]
        records = self.loop.predict(hyps, {"sentence": sentence})
        self.loop.observe(
            records,
            {"type": "user_correction", "is_key": is_key},
            source="user_correction",
        )
        return {"corrected": True}

    def stats(self):
        hyps = self.store.find_hypotheses(kind="key_sentence")
        return {
            "total_summaries": len(self.summaries),
            "total_hypotheses": len(hyps),
            "active": sum(1 for h in hyps if h.status == "active"),
            "recent": self.summaries[-1] if self.summaries else None,
        }

    def close(self):
        if self._owns_store:
            self.store.close()