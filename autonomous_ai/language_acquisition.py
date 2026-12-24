"""Language acquisition — 가설 기반 단어 학습.

기존(통계): 미지 단어 카운트 ≥ 3 → 학습
신규(가설): "W는 단어다" 가설 → 예측 → 검증 → 수정

가설 생성:
- 구조적 관찰: 문맥에서 미지 단어 W가 알려진 단어들 사이에 등장

검증:
- 문맥 일관성: W가 서로 다른 문맥(다른 앞뒤 단어)에서 등장하는가
- 사용자 확인/거부
"""
import re
import time
from collections import defaultdict

from .hypothesis import (
    HypothesisStore, LearningLoop, Predictor, Verifier,
    DirectBlameAssigner, Repairer,
)


class WordPredictor(Predictor):
    """가설 "W는 단어"를 입력에 적용."""

    def predict(self, hypothesis, input_data):
        text = input_data.get("text", "")
        if not text:
            return None
        word = hypothesis.content.get("word")
        if not word:
            return None
        if word not in text:
            return None
        return {
            "word": word,
            "appears": True,
        }


class WordVerifier(Verifier):
    """예측 검증."""

    def verify(self, prediction, observation):
        obs_type = observation.get("type")
        if obs_type == "user_confirmation":
            return {
                "correct": bool(observation.get("is_word", False)),
                "evidence": {"note": "user confirmation"},
            }
        if obs_type == "user_rejection":
            return {
                "correct": False,
                "evidence": {"note": "user rejected"},
            }
        if obs_type == "context_consistency":
            return {
                "correct": bool(observation.get("consistent", True)),
                "evidence": observation.get("evidence"),
            }
        return {"correct": True, "evidence": None}


class WordRepairer(Repairer):
    """실패한 가설 수정."""

    def repair(self, culprit, failure_context):
        obs = failure_context.get("observation", {})
        obs_type = obs.get("type")
        actions = []

        if obs_type == "user_rejection":
            actions.append({
                "action": "retire",
                "reason": "user rejected word",
            })
        elif obs_type == "user_confirmation":
            if not obs.get("is_word", False):
                actions.append({
                    "action": "retire",
                    "reason": "user says not a word",
                })
        elif obs_type == "context_consistency":
            if not obs.get("consistent", True):
                actions.append({
                    "action": "suspect",
                    "reason": "inconsistent contexts",
                })

        return actions


class LanguageAcquisition:
    """가설 기반 언어 습득기."""

    def __init__(self, knowledge, morphology, syntax,
                 hypothesis_store=None, **kwargs):
        self.knowledge = knowledge
        self.morphology = morphology
        self.syntax = syntax
        self.store = hypothesis_store or HypothesisStore("hypotheses.db")
        self._owns_store = hypothesis_store is None
        self.loop = LearningLoop(
            self.store,
            WordPredictor(),
            WordVerifier(),
            DirectBlameAssigner(),
            WordRepairer(),
        )
        self.known_words = set()
        self.unknown_words = defaultdict(int)
        self.word_contexts = defaultdict(list)
        self.acquisition_log = []

    def observe(self, text):
        """텍스트 관찰: 미지 단어 수집 + 문맥 저장."""
        words = re.findall(r"[가-힣A-Za-z]{2,}", text)
        for idx, w in enumerate(words):
            stem, _ = self.morphology.strip(w)
            if not stem:
                continue
            if stem in self.known_words:
                continue
            self.unknown_words[stem] += 1
            context = {
                "before": words[idx - 1] if idx > 0 else None,
                "after": words[idx + 1] if idx < len(words) - 1 else None,
                "sentence": text[:200],
            }
            if len(self.word_contexts[stem]) < 5:
                self.word_contexts[stem].append(context)

    def learn_word(self, word, meaning=None, kind="entity"):
        """단어 학습. 가설로 등록하고 concepts에 추가."""
        self.known_words.add(word)
        self.knowledge.add_concept(word, kind=kind, description=meaning)
        if meaning:
            self.knowledge.add_fact(
                word, "is", meaning,
                source="language_acquisition", confidence=0.7,
            )

        existing = self.store.find_matching(
            kind="word",
            predicate=lambda c, w=word: c.get("word") == w,
            status=None,
        )
        if not existing:
            self.store.add_hypothesis(
                kind="word",
                content={"word": word, "kind": kind},
                created_from={"source": "acquisition"},
            )

        self.acquisition_log.append({
            "word": word, "meaning": meaning, "kind": kind,
            "timestamp": int(time.time()),
        })
        return {"word": word, "learned": True}

    def infer_meaning(self, word):
        """문맥에서 의미 추론 (구조적)."""
        contexts = self.word_contexts.get(word, [])
        if not contexts:
            return None

        before_words = [c["before"] for c in contexts if c["before"]]
        after_words = [c["after"] for c in contexts if c["after"]]

        unique_before = list(dict.fromkeys(before_words))
        unique_after = list(dict.fromkeys(after_words))

        if not unique_before and not unique_after:
            return None

        return {
            "word": word,
            "likely_before": unique_before[:2],
            "likely_after": unique_after[:2],
            "context_count": len(contexts),
        }

    def _verify_context_consistency(self, word):
        """문맥 일관성 검증.

        구조적 기준: W가 서로 다른 앞뒤 단어 조합으로 등장하는가.
        (같은 문맥에서만 나오면 우연한 조각일 수 있음)
        """
        contexts = self.word_contexts.get(word, [])
        if len(contexts) < 2:
            return {"consistent": False, "evidence": {"contexts": len(contexts)}}

        distinct_pairs = set()
        for c in contexts:
            pair = (c.get("before"), c.get("after"))
            distinct_pairs.add(pair)

        return {
            "consistent": len(distinct_pairs) >= 2,
            "evidence": {
                "contexts": len(contexts),
                "distinct_contexts": len(distinct_pairs),
            },
        }

    def acquire_from_context(self, min_occurrences=3):
        """문맥에서 자동으로 단어 학습.

        min_occurrences 인자는 호환성용. 통계로는 쓰지 않음.
        구조적 검증(문맥 일관성)으로만 채택.
        """
        learned = 0
        for word in list(self.unknown_words.keys()):
            if word in self.known_words:
                continue
            consistency = self._verify_context_consistency(word)
            if not consistency["consistent"]:
                continue

            hyps = self.store.find_matching(
                kind="word",
                predicate=lambda c, w=word: c.get("word") == w,
                status="active",
            )
            if not hyps:
                hyp = self.store.add_hypothesis(
                    kind="word",
                    content={"word": word, "kind": "entity"},
                    created_from={
                        "source": "context_consistency",
                        "contexts": self.word_contexts.get(word, [])[:3],
                    },
                )
                hyps = [hyp]

            records = self.loop.predict(hyps, {"text": word})
            self.loop.observe(
                records,
                {
                    "type": "context_consistency",
                    "consistent": consistency["consistent"],
                    "evidence": consistency["evidence"],
                },
                source="self_consistency",
            )

            meaning = self.infer_meaning(word)
            self.learn_word(word, meaning=str(meaning) if meaning else None)
            learned += 1

        return {
            "learned": learned,
            "candidates": len(self.unknown_words),
        }

    def correct(self, word, is_word=True, meaning=None):
        """사용자 정정: W는 단어다/아니다."""
        hyps = self.store.find_matching(
            kind="word",
            predicate=lambda c, w=word: c.get("word") == w,
            status="active",
        )
        if is_word:
            if hyps:
                records = self.loop.predict(hyps, {"text": word})
                self.loop.observe(
                    records,
                    {"type": "user_confirmation", "is_word": True},
                    source="user_correction",
                )
            else:
                self.store.add_hypothesis(
                    kind="word",
                    content={"word": word, "kind": "entity"},
                    created_from={"source": "user_correction"},
                )
            self.learn_word(word, meaning=meaning)
        else:
            if hyps:
                records = self.loop.predict(hyps, {"text": word})
                self.loop.observe(
                    records,
                    {"type": "user_rejection"},
                    source="user_correction",
                )
            self.known_words.discard(word)
        return {"corrected": True, "word": word, "is_word": is_word}

    def get_unknown_words(self, limit=10):
        """아직 모르는 단어."""
        unknown = [
            (w, c) for w, c in self.unknown_words.items()
            if w not in self.known_words
        ]
        unknown.sort(key=lambda x: -x[1])
        return [{"word": w, "count": c} for w, c in unknown[:limit]]

    def stats(self):
        hyps = self.store.find_hypotheses(kind="word")
        return {
            "known_words": len(self.known_words),
            "unknown_words": len(self.unknown_words),
            "acquisitions": len(self.acquisition_log),
            "total_hypotheses": len(hyps),
            "active": sum(1 for h in hyps if h.status == "active"),
            "suspect": sum(1 for h in hyps if h.status == "suspect"),
            "retired": sum(1 for h in hyps if h.status == "retired"),
            "recent": self.acquisition_log[-1] if self.acquisition_log else None,
        }

    def close(self):
        if self._owns_store:
            self.store.close()