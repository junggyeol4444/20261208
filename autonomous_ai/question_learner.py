"""Question learner — 가설 기반 질문 패턴 학습.

기존(통계): 어미 카운트 q_count >= 3 and q_count > a_count * 2
신규(가설): "어미 E는 질문 표지" 가설 → 예측 → 검증 → 수정

구조적 신호 "?"는 언어 무관이므로 유지.
"""
import json
import os
import re

from .hypothesis import HypothesisStore


def _extract_ending(text):
    """마지막 어절에서 문장부호를 제거한 어미 추출 (1~3글자)."""
    if not text:
        return None
    words = text.strip().split()
    if not words:
        return None
    last = words[-1]
    stripped = re.sub(r"[?!.,;:]+$", "", last)
    if len(stripped) < 2:
        return None
    return stripped[-min(3, len(stripped)):]


class QuestionLearner:
    """가설 기반 질문 패턴 학습기."""

    def __init__(self, hypothesis_store=None, **kwargs):
        self.store = hypothesis_store or HypothesisStore("hypotheses.db")
        self._owns_store = hypothesis_store is None
        self._active_endings_cache = None

    # --- 관찰 ---

    def observe_question(self, text):
        """질문 관찰. 끝 어미에서 후보 가설 생성 또는 검증."""
        ending = _extract_ending(text)
        if not ending:
            return
        existing = self.store.find_matching(
            kind="question_ending",
            predicate=lambda c, e=ending: c.get("ending") == e,
            status=None,
        )
        if existing:
            hyp = existing[0]
            pid = self.store.record_prediction(
                hyp.id, {"text": text[:100]},
                {"ending": ending, "is_question": True},
            )
            self.store.record_verdict(
                pid, correct=True, source="prediction_observation",
                evidence={"note": "observed as question"},
            )
            if hyp.status == "suspect":
                self.store.update_status(hyp.id, "active")
                self.store.record_repair(
                    hyp.id, "adjust", hyp.content, None,
                    "reconfirmed as question",
                )
                self._invalidate_cache()
            return
        self.store.add_hypothesis(
            kind="question_ending",
            content={"ending": ending},
            created_from={
                "source": "observed_question",
                "text": text[:100],
            },
        )
        self._invalidate_cache()

    def observe_answer(self, text):
        """답변 관찰. 이 어미가 질문 표지가 아님을 기록."""
        ending = _extract_ending(text)
        if not ending:
            return
        active = self.store.find_matching(
            kind="question_ending",
            predicate=lambda c, e=ending: c.get("ending") == e,
            status="active",
        )
        for hyp in active:
            pid = self.store.record_prediction(
                hyp.id, {"text": text[:100]},
                {"ending": ending, "is_question": True},
            )
            self.store.record_verdict(
                pid, correct=False, source="prediction_observation",
                evidence={"note": "observed as answer"},
            )
            self.store.update_status(hyp.id, "suspect")
            self.store.record_repair(
                hyp.id, "suspect", hyp.content, None,
                "observed as answer",
            )
        suspect = self.store.find_matching(
            kind="question_ending",
            predicate=lambda c, e=ending: c.get("ending") == e,
            status="suspect",
        )
        for hyp in suspect:
            self.store.update_status(hyp.id, "retired")
            self.store.record_repair(
                hyp.id, "retire", hyp.content, None,
                "repeatedly observed as answer",
            )
        self._invalidate_cache()

    # --- 적용 ---

    def _get_active_endings(self):
        if self._active_endings_cache is None:
            hyps = self.store.find_matching(
                kind="question_ending",
                predicate=lambda c: bool(c.get("ending")),
                status="active",
            )
            self._active_endings_cache = {
                h.content["ending"] for h in hyps
            }
        return self._active_endings_cache

    def _invalidate_cache(self):
        self._active_endings_cache = None

    def is_question(self, text):
        """질문 여부 판별.

        "?"는 언어 무관 보편 신호이므로 항상 신뢰.
        그 외에는 활성 가설 어미로 판별.
        """
        text = text.strip()
        if not text:
            return False
        if text.endswith("?"):
            return True
        ending = _extract_ending(text)
        if not ending:
            return False
        return ending in self._get_active_endings()

    # --- 사용자 정정 ---

    def correct(self, text, is_question):
        """사용자 정정: 이 텍스트는 질문이다/아니다."""
        ending = _extract_ending(text)
        if not ending:
            return {"corrected": False, "reason": "no ending"}

        hyps = self.store.find_matching(
            kind="question_ending",
            predicate=lambda c, e=ending: c.get("ending") == e,
            status=None,
        )

        if is_question:
            if hyps:
                hyp = hyps[0]
                pid = self.store.record_prediction(
                    hyp.id, {"text": text[:100]},
                    {"ending": ending, "is_question": True},
                )
                self.store.record_verdict(
                    pid, correct=True, source="user_correction",
                    evidence={"note": "user says question"},
                )
                if hyp.status != "active":
                    self.store.update_status(hyp.id, "active")
                    self.store.record_repair(
                        hyp.id, "adjust", hyp.content, None,
                        "user correction: is question",
                    )
            else:
                self.store.add_hypothesis(
                    kind="question_ending",
                    content={"ending": ending},
                    created_from={
                        "source": "user_correction",
                        "text": text[:100],
                    },
                )
        else:
            for hyp in hyps:
                pid = self.store.record_prediction(
                    hyp.id, {"text": text[:100]},
                    {"ending": ending, "is_question": True},
                )
                self.store.record_verdict(
                    pid, correct=False, source="user_correction",
                    evidence={"note": "user says not question"},
                )
                if hyp.status == "active":
                    self.store.update_status(hyp.id, "retired")
                    self.store.record_repair(
                        hyp.id, "retire", hyp.content, None,
                        "user correction: not question",
                    )

        self._invalidate_cache()
        return {"corrected": True, "text": text[:100], "is_question": is_question}

    # --- 조회 ---

    def get_question_words(self, min_count=3):
        """호환성: 활성 가설 어미 목록."""
        hyps = self.store.find_matching(
            kind="question_ending",
            predicate=lambda c: bool(c.get("ending")),
            status="active",
        )
        return [(h.content["ending"], 1, 0) for h in hyps]

    def stats(self):
        hyps = self.store.find_hypotheses(kind="question_ending")
        return {
            "total_hypotheses": len(hyps),
            "active": sum(1 for h in hyps if h.status == "active"),
            "suspect": sum(1 for h in hyps if h.status == "suspect"),
            "retired": sum(1 for h in hyps if h.status == "retired"),
            "learned_endings": [
                h.content["ending"] for h in hyps if h.status == "active"
            ],
            "question_words": self.get_question_words(),
        }

    # --- 호환성: save/load ---

    def save(self, path):
        """JSON으로 가설 저장 (호환성)."""
        hyps = self.store.find_hypotheses(kind="question_ending")
        data = {
            "hypotheses": [
                {
                    "id": h.id,
                    "content": h.content,
                    "status": h.status,
                    "created_from": h.created_from,
                }
                for h in hyps
            ],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return True

    def load(self, path):
        """JSON에서 가설 로드 (호환성)."""
        if not os.path.exists(path):
            return False
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            return False
        hyps = data.get("hypotheses", [])
        for h in hyps:
            content = h.get("content", {})
            ending = content.get("ending")
            if not ending:
                continue
            existing = self.store.find_matching(
                kind="question_ending",
                predicate=lambda c, e=ending: c.get("ending") == e,
                status=None,
            )
            if existing:
                continue
            self.store.add_hypothesis(
                kind="question_ending",
                content=content,
                created_from=h.get("created_from"),
                status=h.get("status", "active"),
            )
        self._invalidate_cache()
        return True

    def close(self):
        if self._owns_store:
            self.store.close()