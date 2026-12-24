"""Emotion — 가설 기반 감정 상태 추적.

기존(통계/하드코딩): POSITIVE/NEGATIVE 단어 리스트로 valence 계산
신규(가설): "단어 W는 긍정/부정 감정 표지" 가설 → 예측 → 검증 → 수정

가설:
- kind="emotion_word", content={"word": W, "polarity": "positive"|"negative"}

가설 생성:
- 사용자 정정: "그건 긍정 표현이야"
- 구조적 관찰: 사용자가 부정 피드백("아니", "틀려") 후 사용한 단어 → 부정 후보
  사용자가 긍정 피드백("고마", "좋아") 후 사용한 단어 → 긍정 후보

검증:
- 사용자 정정 (최우선)
- 후속 발화의 감정 일관성

valence/arousal 계산:
- 통계적 카운트 아님.
- 활성 가설 중 발화에 등장하는 것의 개수로만.
"""
import time
from collections import deque

from .hypothesis import (
    HypothesisStore, LearningLoop, Predictor, Verifier,
    DirectBlameAssigner, Repairer,
)


class EmotionPredictor(Predictor):
    """가설 "단어 W는 감정 표지"를 발화에 적용."""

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
            "polarity": hypothesis.content.get("polarity"),
            "applies": True,
        }


class EmotionVerifier(Verifier):
    """예측 검증."""

    def verify(self, prediction, observation):
        obs_type = observation.get("type")
        if obs_type == "user_correction":
            expected = observation.get("polarity")
            got = prediction.get("polarity")
            return {
                "correct": expected == got,
                "evidence": {"expected": expected, "got": got},
            }
        if obs_type == "feedback_consistency":
            return {
                "correct": bool(observation.get("consistent", True)),
                "evidence": observation.get("evidence"),
            }
        return {"correct": True, "evidence": None}


class EmotionRepairer(Repairer):
    """실패한 가설 수정."""

    def repair(self, culprit, failure_context):
        obs = failure_context.get("observation", {})
        obs_type = obs.get("type")
        actions = []

        if obs_type == "user_correction":
            expected = obs.get("polarity")
            word = culprit.content.get("word")
            if expected and expected != culprit.content.get("polarity"):
                actions.append({
                    "action": "retire",
                    "reason": f"user correction: '{word}' is {expected}",
                })
                actions.append({
                    "action": "spawn",
                    "new_hypotheses": [{
                        "kind": "emotion_word",
                        "content": {
                            "word": word,
                            "polarity": expected,
                        },
                    }],
                    "reason": f"new polarity for '{word}'",
                })
        elif obs_type == "feedback_consistency":
            if not obs.get("consistent", True):
                actions.append({
                    "action": "suspect",
                    "reason": "inconsistent with feedback",
                })

        return actions


class EmotionState:
    """가설 기반 감정 상태."""

    def __init__(self, max_history=50, hypothesis_store=None, **kwargs):
        self.valence = 0.0
        self.arousal = 0.0
        self.history = deque(maxlen=max_history)
        self.store = hypothesis_store or HypothesisStore("hypotheses.db")
        self._owns_store = hypothesis_store is None
        self.loop = LearningLoop(
            self.store,
            EmotionPredictor(),
            EmotionVerifier(),
            DirectBlameAssigner(),
            EmotionRepairer(),
        )
        self._pending_feedback = None  # 직전 사용자 피드백 (긍정/부정)
        self._init_seed_hypotheses()

    def _init_seed_hypotheses(self):
        """씨앗 가설 초기화.

        하드코딩 리스트가 아니라 "초기 가설"로 등록.
        사용자 정정으로 언제든 수정 가능.
        """
        seed_words = {
            "좋아": "positive",
            "고마": "positive",
            "감사": "positive",
            "멋져": "positive",
            "훌륭": "positive",
            "잘했": "positive",
            "최고": "positive",
            "사랑": "positive",
            "행복": "positive",
            "기뻐": "positive",
            "재밌": "positive",
            "신나": "positive",
            "싫어": "negative",
            "나빠": "negative",
            "화나": "negative",
            "짜증": "negative",
            "실망": "negative",
            "최악": "negative",
            "미워": "negative",
            "슬퍼": "negative",
            "우울": "negative",
            "화가": "negative",
            "힘들": "negative",
            "괴로": "negative",
        }
        for word, polarity in seed_words.items():
            existing = self.store.find_matching(
                kind="emotion_word",
                predicate=lambda c, w=word: c.get("word") == w,
                status=None,
            )
            if existing:
                continue
            self.store.add_hypothesis(
                kind="emotion_word",
                content={"word": word, "polarity": polarity},
                created_from={"source": "seed_hypothesis"},
            )

    def _get_active_emotion_words(self):
        hyps = self.store.find_matching(
            kind="emotion_word",
            predicate=lambda c: bool(c.get("word")),
            status="active",
        )
        return hyps

    def update_from_text(self, text):
        """텍스트에서 감정 상태 갱신."""
        text_lower = text.lower()

        # 활성 가설로 발화의 감정 단어 매칭
        hyps = self._get_active_emotion_words()
        matched_positive = []
        matched_negative = []
        for h in hyps:
            word = h.content.get("word")
            polarity = h.content.get("polarity")
            if word and word in text_lower:
                if polarity == "positive":
                    matched_positive.append(h)
                elif polarity == "negative":
                    matched_negative.append(h)

        pos = len(matched_positive)
        neg = len(matched_negative)
        delta = (pos - neg) * 0.3
        self.valence = max(-1.0, min(1.0, self.valence * 0.7 + delta))

        if "!" in text or "?" in text:
            self.arousal = min(1.0, self.arousal + 0.1)
        else:
            self.arousal = max(0.0, self.arousal * 0.9)

        # 매칭된 가설 예측-검증 기록
        if matched_positive or matched_negative:
            all_matched = matched_positive + matched_negative
            records = self.loop.predict(all_matched, {"text": text})
            # 자기 일관성: 매칭된 가설이 실제로 발화의 감정과 일치하는가
            # (여기서는 매칭 자체를 일관성으로 봄)
            self.loop.observe(
                records,
                {
                    "type": "feedback_consistency",
                    "consistent": True,
                    "evidence": {
                        "positive_matches": len(matched_positive),
                        "negative_matches": len(matched_negative),
                    },
                },
                source="self_consistency",
            )

        # 직전 피드백이 있으면 새 단어 학습 시도
        if self._pending_feedback is not None:
            self._learn_from_feedback(text, self._pending_feedback)
            self._pending_feedback = None

        self.history.append({
            "timestamp": int(time.time()),
            "valence": self.valence,
            "arousal": self.arousal,
            "text": text[:50],
        })
        return self.get_state()

    def _learn_from_feedback(self, text, feedback_polarity):
        """직전 피드백 이후 사용된 새 단어를 감정 표지로 학습.

        구조적 관찰: 피드백 이후 사용된 단어 중
        아직 감정 표지로 등록되지 않은 것 → 후보 가설.
        """
        import re
        words = re.findall(r"[가-힣A-Za-z]{2,}", text)
        for w in words:
            existing = self.store.find_matching(
                kind="emotion_word",
                predicate=lambda c, w=w: c.get("word") == w,
                status=None,
            )
            if existing:
                continue
            self.store.add_hypothesis(
                kind="emotion_word",
                content={"word": w, "polarity": feedback_polarity},
                created_from={
                    "source": "feedback_context",
                    "feedback": feedback_polarity,
                    "text": text[:100],
                },
            )

    def record_feedback(self, feedback):
        """사용자 피드백 기록: 다음 발화에서 새 감정 단어 학습."""
        if feedback == "positive":
            self._pending_feedback = "positive"
        elif feedback == "negative":
            self._pending_feedback = "negative"

    def correct(self, word, polarity):
        """사용자 정정: 이 단어는 긍정/부정 감정 표지다."""
        hyps = self.store.find_matching(
            kind="emotion_word",
            predicate=lambda c, w=word: c.get("word") == w,
            status="active",
        )
        if hyps:
            records = self.loop.predict(hyps, {"text": word})
            self.loop.observe(
                records,
                {"type": "user_correction", "polarity": polarity},
                source="user_correction",
            )
        else:
            self.store.add_hypothesis(
                kind="emotion_word",
                content={"word": word, "polarity": polarity},
                created_from={"source": "user_correction"},
            )
        return {"corrected": True, "word": word, "polarity": polarity}

    def get_state(self):
        return {
            "valence": round(self.valence, 3),
            "arousal": round(self.arousal, 3),
            "label": self._label(),
        }

    def _label(self):
        if self.valence > 0.3:
            return "happy"
        if self.valence < -0.3:
            return "sad"
        if self.arousal > 0.5:
            return "excited"
        return "neutral"

    def affect_response(self, text):
        label = self._label()
        if label == "excited":
            return text + "!"
        return text

    def stats(self):
        hyps = self.store.find_hypotheses(kind="emotion_word")
        return {
            "current": self.get_state(),
            "history_size": len(self.history),
            "total_hypotheses": len(hyps),
            "active": sum(1 for h in hyps if h.status == "active"),
            "suspect": sum(1 for h in hyps if h.status == "suspect"),
            "retired": sum(1 for h in hyps if h.status == "retired"),
        }

    def close(self):
        if self._owns_store:
            self.store.close()