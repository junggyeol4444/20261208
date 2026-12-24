"""Morphology learner — 가설 기반 형태소 학습.

기존(통계): 접미사 diversity ≥ N → 조사
신규(가설): "접미사 S는 조사다" 가설 → 예측 → 검증 → 수정

가설 생성:
- 사용자 정정: "사과는 = 사과 + 는" → 가설 "는은 조사"
- 구조적 관찰: 두 어절이 공통 접두사를 가지면, 다른 부분을 조사 후보로

가설 선택:
- 빈도 아님. "현재 입력에 적용 가능한가" + "모순이 없는가"로만.
- 검증 소스: user_correction > self_consistency > prediction_observation

컴퓨터 강점 활용:
- 완벽한 기억: 모든 어절 저장 (제한 없음)
- 빠른 검색: 접두사 인덱스 (dict)로 O(1) 검색
- 대량 처리: 접두사 그룹에서 접미사 후보 일괄 추출
"""
from collections import defaultdict

from .hypothesis import (
    HypothesisStore, LearningLoop, Predictor, Verifier,
    DirectBlameAssigner, Repairer,
)


class MorphologyPredictor(Predictor):
    """가설 "접미사 S는 조사"를 어절에 적용해 분리를 예측."""

    def predict(self, hypothesis, input_data):
        word = input_data.get("word")
        if not word:
            return None
        suffix = hypothesis.content.get("suffix")
        if not suffix:
            return None
        if word.endswith(suffix) and len(word) > len(suffix):
            return {
                "word": word,
                "stem": word[:-len(suffix)],
                "particle": suffix,
                "applies": True,
            }
        return {"word": word, "applies": False}


class MorphologyVerifier(Verifier):
    """예측 검증."""

    def verify(self, prediction, observation):
        obs_type = observation.get("type")
        word = prediction.get("word")

        if obs_type == "user_correction":
            if observation.get("word") != word:
                return {"correct": True, "evidence": {"note": "different word"}}
            correct = (
                prediction.get("applies")
                and prediction.get("stem") == observation.get("stem")
                and prediction.get("particle") == observation.get("particle")
            )
            return {
                "correct": correct,
                "evidence": {
                    "expected": {
                        "stem": observation.get("stem"),
                        "particle": observation.get("particle"),
                    },
                    "got": {
                        "stem": prediction.get("stem"),
                        "particle": prediction.get("particle"),
                    },
                },
            }

        if obs_type == "consistency":
            correct = prediction.get("stem") == observation.get("stem")
            return {
                "correct": correct,
                "evidence": {
                    "expected_stem": observation.get("stem"),
                    "got_stem": prediction.get("stem"),
                },
            }

        return {"correct": True, "evidence": None}


class MorphologyRepairer(Repairer):
    """실패한 가설 수정."""

    def repair(self, culprit, failure_context):
        obs = failure_context.get("observation", {})
        obs_type = obs.get("type")
        actions = []

        if obs_type == "user_correction":
            expected_particle = obs.get("particle")
            expected_stem = obs.get("stem")
            word = obs.get("word")

            if culprit.content.get("suffix") != expected_particle:
                actions.append({
                    "action": "retire",
                    "reason": (
                        f"user correction: '{word}' = "
                        f"'{expected_stem}' + '{expected_particle}'"
                    ),
                })
                if expected_particle:
                    actions.append({
                        "action": "spawn",
                        "new_hypotheses": [{
                            "kind": "particle",
                            "content": {"suffix": expected_particle},
                        }],
                        "reason": (
                            f"user correction created particle "
                            f"'{expected_particle}'"
                        ),
                    })
            else:
                actions.append({
                    "action": "suspect",
                    "reason": "same suffix but different stem",
                })

        elif obs_type == "consistency":
            actions.append({
                "action": "suspect",
                "reason": "inconsistent stem across words",
            })

        return actions


class MorphologyLearner:
    """가설 기반 형태소 학습기."""

    def __init__(self, hypothesis_store=None, **kwargs):
        self.store = hypothesis_store or HypothesisStore("hypotheses.db")
        self._owns_store = hypothesis_store is None
        self.loop = LearningLoop(
            self.store,
            MorphologyPredictor(),
            MorphologyVerifier(),
            DirectBlameAssigner(),
            MorphologyRepairer(),
        )
        # 완벽한 기억: 모든 어절 저장 (제한 없음)
        self._observed_words = []
        # 빠른 검색: 접두사 → 어절 set
        self._prefix_index = defaultdict(set)
        # 대량 처리: 접두사 → 접미사 후보 set
        self._suffix_candidates = defaultdict(set)
        self._active_particles_cache = None

    # --- 관찰 ---

    def observe(self, sentences):
        """문장 관찰. 모든 어절 저장 + 접두사 인덱스."""
        for sent in sentences:
            words = sent.split()
            for word in words:
                if len(word) < 2:
                    continue
                self._observed_words.append(word)
                _, particle = self.strip(word)
                if particle is None:
                    self._index_word(word)

    def _index_word(self, word):
        """모든 접두사(2글자 이상)에 대해 인덱스에 추가.

        예: "사과는" → prefix "사과" → suffix "는"
        """
        for i in range(2, len(word)):
            prefix = word[:i]
            suffix = word[i:]
            if 1 <= len(suffix) <= 3:
                self._prefix_index[prefix].add(word)
                self._suffix_candidates[prefix].add(suffix)

    # --- 학습 ---

    def learn(self):
        """접두사 그룹에서 접미사 후보 추출.

        접두사 P에 대해 서로 다른 접미사가 2개 이상이면
        그 접미사들을 조사 후보로 등록.
        """
        for prefix, suffixes in list(self._suffix_candidates.items()):
            if len(suffixes) < 2:
                continue
            for suffix in suffixes:
                existing = self.store.find_matching(
                    kind="particle",
                    predicate=lambda c, s=suffix: c.get("suffix") == s,
                    status=None,
                )
                if existing:
                    continue
                hyp = self.store.add_hypothesis(
                    kind="particle",
                    content={"suffix": suffix},
                    created_from={
                        "source": "structural_observation",
                        "prefix": prefix,
                        "words": list(self._prefix_index[prefix])[:5],
                    },
                )
                self._verify_consistency(hyp)
        self._suffix_candidates.clear()
        self._invalidate_particles_cache()

    def _verify_consistency(self, hyp):
        """가설의 자기 일관성 검증.

        같은 가설로 분리되는 어절들의 stem이 일관되는지 확인.
        """
        suffix = hyp.content.get("suffix")
        if not suffix:
            return

        stems = defaultdict(list)
        for word in self._observed_words:
            if word.endswith(suffix) and len(word) > len(suffix):
                stem = word[:-len(suffix)]
                stems[stem].append(word)

        if not stems:
            return

        consistent = any(len(words) >= 2 for words in stems.values())
        if not consistent:
            self.store.update_status(hyp.id, "suspect")
            self.store.record_repair(
                hyp.id, "suspect", hyp.content, None,
                "no consistent stem across observed words",
            )

    # --- 적용 ---

    def _get_active_particles(self):
        if self._active_particles_cache is None:
            hyps = self.store.find_matching(
                kind="particle",
                predicate=lambda c: bool(c.get("suffix")),
                status="active",
            )
            self._active_particles_cache = sorted(
                [h.content["suffix"] for h in hyps],
                key=lambda s: -len(s),
            )
        return self._active_particles_cache

    def _invalidate_particles_cache(self):
        self._active_particles_cache = None

    def strip(self, word):
        """활성 가설로 어절에서 조사를 분리."""
        if not word or len(word) < 2:
            return word, None
        for particle in self._get_active_particles():
            if word.endswith(particle) and len(word) > len(particle):
                return word[:-len(particle)], particle
        return word, None

    def get_particle(self, word):
        _, particle = self.strip(word)
        return particle

    def get_stem(self, word):
        stem, _ = self.strip(word)
        return stem

    # --- 사용자 정정 ---

    def correct(self, word, stem, particle):
        """사용자 정정: word = stem + particle."""
        current_stem, current_particle = self.strip(word)

        hyps = []
        if current_particle:
            hyps = self.store.find_matching(
                kind="particle",
                predicate=lambda c, p=current_particle: c.get("suffix") == p,
                status=None,
            )

        if hyps:
            hyp = hyps[0]
            prediction = {
                "word": word,
                "stem": current_stem,
                "particle": current_particle,
                "applies": current_particle is not None,
            }
            pid = self.store.record_prediction(hyp.id, {"word": word}, prediction)
            is_correct = (
                current_stem == stem and current_particle == particle
            )
            self.store.record_verdict(
                pid, correct=is_correct, source="user_correction",
                evidence={"expected_stem": stem, "expected_particle": particle},
            )
            if not is_correct:
                if particle is None:
                    self.store.update_status(hyp.id, "retired")
                    self.store.record_repair(
                        hyp.id, "retire", hyp.content, None,
                        f"user correction: '{word}' = '{stem}' (no particle)",
                    )
                elif current_particle != particle:
                    self.store.update_status(hyp.id, "retired")
                    self.store.record_repair(
                        hyp.id, "retire", hyp.content, None,
                        f"user correction: '{word}' = '{stem}' + '{particle}'",
                    )
                    self.store.add_hypothesis(
                        kind="particle",
                        content={"suffix": particle},
                        created_from={
                            "source": "user_correction",
                            "word": word,
                            "stem": stem,
                        },
                    )
                else:
                    self.store.update_status(hyp.id, "suspect")
                    self.store.record_repair(
                        hyp.id, "suspect", hyp.content, None,
                        "same suffix but different stem",
                    )
        else:
            if particle:
                existing = self.store.find_matching(
                    kind="particle",
                    predicate=lambda c, p=particle: c.get("suffix") == p,
                    status=None,
                )
                if existing:
                    self.store.update_status(existing[0].id, "active")
                    self.store.record_repair(
                        existing[0].id, "adjust",
                        existing[0].content, None,
                        "user correction reactivated",
                    )
                else:
                    self.store.add_hypothesis(
                        kind="particle",
                        content={"suffix": particle},
                        created_from={
                            "source": "user_correction",
                            "word": word,
                            "stem": stem,
                        },
                    )

        self._invalidate_particles_cache()
        return {"word": word, "stem": stem, "particle": particle}

    # --- 조회 ---

    @property
    def learned_particles(self):
        hyps = self.store.find_matching(
            kind="particle",
            predicate=lambda c: bool(c.get("suffix")),
            status="active",
        )
        return sorted(
            [h.content["suffix"] for h in hyps],
            key=lambda s: -len(s),
        )

    def stats(self):
        hyps = self.store.find_hypotheses(kind="particle")
        return {
            "total_hypotheses": len(hyps),
            "active": sum(1 for h in hyps if h.status == "active"),
            "suspect": sum(1 for h in hyps if h.status == "suspect"),
            "retired": sum(1 for h in hyps if h.status == "retired"),
            "learned_particles": self.learned_particles,
        }

    def close(self):
        if self._owns_store:
            self.store.close()