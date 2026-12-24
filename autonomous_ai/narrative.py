"""Narrative — 가설 기반 이야기 구조 이해.

기존(통계): 등장 횟수 ≥ 2 → 인물
신규(가설): "개념 C는 등장인물이다" 가설 → 예측 → 검증 → 수정

구조적 인물 판단 (통계 아님):
- 첫 문장에 등장하는 명사 (구조적 위치)
- 대문자로 시작하는 단어 (구조적 표지)
- 화자로 지칭되는 단어 ("~가 말했다" 같은 구조)
"""
import re
import time

from .hypothesis import (
    HypothesisStore, LearningLoop, Predictor, Verifier,
    DirectBlameAssigner, Repairer,
)


class CharacterPredictor(Predictor):
    """가설 "개념 C는 등장인물"을 입력에 적용."""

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
            "is_character": True,
            "applies": True,
        }


class CharacterVerifier(Verifier):
    """예측 검증."""

    def verify(self, prediction, observation):
        obs_type = observation.get("type")
        if obs_type == "structural_check":
            return {
                "correct": bool(observation.get("is_character", False)),
                "evidence": observation.get("evidence"),
            }
        if obs_type == "user_correction":
            return {
                "correct": bool(observation.get("is_character", False)),
                "evidence": {"note": "user correction"},
            }
        return {"correct": True, "evidence": None}


class CharacterRepairer(Repairer):
    """실패한 가설 수정."""

    def repair(self, culprit, failure_context):
        obs = failure_context.get("observation", {})
        obs_type = obs.get("type")
        actions = []

        if obs_type in ("structural_check", "user_correction"):
            if not obs.get("is_character", False):
                actions.append({
                    "action": "retire",
                    "reason": "not a character",
                })

        return actions


class NarrativeEngine:
    """가설 기반 이야기 구조 이해."""

    def __init__(self, knowledge, causal=None, episodic=None,
                 hypothesis_store=None, **kwargs):
        self.knowledge = knowledge
        self.causal = causal
        self.episodic = episodic
        self.store = hypothesis_store or HypothesisStore("hypotheses.db")
        self._owns_store = hypothesis_store is None
        self.loop = LearningLoop(
            self.store,
            CharacterPredictor(),
            CharacterVerifier(),
            DirectBlameAssigner(),
            CharacterRepairer(),
        )
        self.stories = []

    def understand(self, text):
        sentences = [s.strip() for s in text.split(".") if s.strip()]
        if len(sentences) < 2:
            return None

        events = []
        for i, sent in enumerate(sentences):
            events.append({
                "order": i + 1,
                "text": sent,
                "type": self._classify_event(sent, i, len(sentences)),
            })

        story = {
            "events": events,
            "structure": self._analyze_structure(events),
            "characters": self._extract_characters(text, sentences),
            "timestamp": int(time.time()),
        }
        self.stories.append(story)
        return story

    def _classify_event(self, sentence, index, total):
        if index == 0:
            return "beginning"
        if index == total - 1:
            return "end"
        return "middle"

    def _analyze_structure(self, events):
        if len(events) < 2:
            return {"type": "simple"}

        has_causal = False
        for i in range(len(events) - 1):
            if self.causal:
                effects = self.causal.get_effects(events[i]["text"][:20])
                if effects:
                    has_causal = True
                    break

        if has_causal:
            return {"type": "causal_narrative", "has_cause_effect": True}
        return {"type": "sequential", "has_cause_effect": False}

    def _extract_characters(self, text, sentences):
        """구조적 인물 추출 (통계 아님).

        - 첫 문장에 등장하는 명사
        - 대문자로 시작하는 단어
        """
        candidates = {}

        # 첫 문장의 명사
        if sentences:
            first_words = re.findall(r"[가-힣]{2,}|[A-Z][a-z]+", sentences[0])
            for w in first_words:
                candidates.setdefault(w, set()).add("first_sentence")

        # 대문자로 시작하는 단어
        for w in re.findall(r"[A-Z][a-z]+", text):
            candidates.setdefault(w, set()).add("capitalized")

        result = []
        for concept, reasons in candidates.items():
            hyps = self.store.find_matching(
                kind="character",
                predicate=lambda x, c=concept: x.get("concept") == c,
                status=None,
            )
            if not hyps:
                hyp = self.store.add_hypothesis(
                    kind="character",
                    content={"concept": concept},
                    created_from={
                        "source": "structural_position",
                        "reasons": sorted(reasons),
                    },
                )
                hyps = [hyp]

            records = self.loop.predict(hyps, {"text": text[:500]})
            self.loop.observe(
                records,
                {
                    "type": "structural_check",
                    "is_character": True,
                    "evidence": {"reasons": sorted(reasons)},
                },
                source="self_consistency",
            )
            result.append(concept)

        return result

    def generate(self, topic, length=3):
        facts = self.knowledge.query_facts(subject=topic)
        if not facts:
            return None

        events = []
        for i, f in enumerate(facts[:length]):
            events.append({
                "order": i + 1,
                "text": f"{f['subject']}는 {f['object']}이다",
                "type": (
                    "beginning" if i == 0
                    else ("end" if i == length - 1 else "middle")
                ),
            })

        return {
            "topic": topic,
            "events": events,
            "structure": {"type": "factual"},
            "text": ". ".join(e["text"] for e in events) + ".",
        }

    def summarize(self, story_index):
        if story_index >= len(self.stories):
            return None
        story = self.stories[story_index]
        events = story.get("events", [])
        if not events:
            return ""
        return " → ".join(e["text"][:30] for e in events[:3])

    def correct(self, concept, is_character):
        """사용자 정정: 이 개념은 인물이다/아니다."""
        hyps = self.store.find_matching(
            kind="character",
            predicate=lambda x, c=concept: x.get("concept") == c,
            status="active",
        )
        if not hyps:
            return {"corrected": False}
        records = self.loop.predict(hyps, {"text": concept})
        self.loop.observe(
            records,
            {"type": "user_correction", "is_character": is_character},
            source="user_correction",
        )
        return {"corrected": True}

    def stats(self):
        hyps = self.store.find_hypotheses(kind="character")
        return {
            "total_stories": len(self.stories),
            "total_hypotheses": len(hyps),
            "active": sum(1 for h in hyps if h.status == "active"),
            "recent": self.stories[-1] if self.stories else None,
        }

    def close(self):
        if self._owns_store:
            self.store.close()