"""Syntax learner — 가설 기반 구문 학습.

기존(통계): 패턴 빈도 ≥ N, 동사 위치 = 최빈 위치
신규(가설): "패턴 P → 역할 R" 가설 → 예측 → 검증 → 수정

가설 생성:
- 구조적 관찰: 문장에 동사(V)가 정확히 하나면 그 위치가 동사,
  앞의 명사(N)들이 인자

가설 선택:
- 빈도 아님. "현재 문장에 적용 가능한가" + "모순이 없는가"로만.
"""
from .hypothesis import (
    HypothesisStore, LearningLoop, Predictor, Verifier,
    DirectBlameAssigner, Repairer,
)


class SyntaxPredictor(Predictor):
    """가설 "패턴 P → 역할 R"을 문장에 적용."""

    def predict(self, hypothesis, input_data):
        pattern = input_data.get("pattern")
        if not pattern:
            return None
        hyp_pattern = hypothesis.content.get("pattern")
        if hyp_pattern != pattern:
            return None
        return {
            "pattern": pattern,
            "roles": hypothesis.content.get("roles"),
            "applies": True,
        }


class SyntaxVerifier(Verifier):
    """예측 검증."""

    def verify(self, prediction, observation):
        obs_type = observation.get("type")
        if obs_type == "user_correction":
            expected = observation.get("roles", {})
            got = prediction.get("roles", {})
            correct = (expected == got)
            return {
                "correct": correct,
                "evidence": {"expected": expected, "got": got},
            }
        if obs_type == "fact_contradiction":
            return {
                "correct": False,
                "evidence": {"note": "extracted fact contradicted"},
            }
        return {"correct": True, "evidence": None}


class SyntaxRepairer(Repairer):
    """실패한 가설 수정."""

    def repair(self, culprit, failure_context):
        obs = failure_context.get("observation", {})
        obs_type = obs.get("type")
        actions = []

        if obs_type == "user_correction":
            expected = obs.get("roles", {})
            actions.append({
                "action": "replace",
                "new_content": {
                    "pattern": culprit.content.get("pattern"),
                    "roles": expected,
                },
                "reason": "user correction of roles",
            })
        elif obs_type == "fact_contradiction":
            actions.append({
                "action": "suspect",
                "reason": "extracted fact contradicted",
            })

        return actions


class SyntaxLearner:
    """가설 기반 구문 학습기."""

    def __init__(self, morphology, hypothesis_store=None, **kwargs):
        # 기존 인자(min_pattern_freq)는 무시.
        self.morphology = morphology
        self.store = hypothesis_store or HypothesisStore("hypotheses.db")
        self._owns_store = hypothesis_store is None
        self.loop = LearningLoop(
            self.store,
            SyntaxPredictor(),
            SyntaxVerifier(),
            DirectBlameAssigner(),
            SyntaxRepairer(),
        )
        self._pending_candidates = []
        self._active_patterns_cache = None

    # --- 관찰 ---

    def observe(self, sentences):
        """문장 관찰. 패턴 계산 + 구조적 관찰로 후보 가설 생성."""
        for sent in sentences:
            words = sent.split()
            if len(words) < 2:
                continue
            pattern = self._compute_pattern(words)
            if not pattern:
                continue
            active = self._get_active_patterns()
            if pattern in active:
                continue

            tokens = pattern.split()
            v_positions = [i for i, t in enumerate(tokens) if t == "V"]
            if len(v_positions) != 1:
                continue

            verb_pos = v_positions[0]
            n_positions = [i for i, t in enumerate(tokens) if t == "N"]
            args = [i for i in n_positions if i < verb_pos]
            if len(args) < 2:
                continue

            self._pending_candidates.append({
                "pattern": pattern,
                "roles": {
                    "arg0": args[0],
                    "arg1": args[1],
                    "verb": verb_pos,
                },
            })

    def _compute_pattern(self, words):
        """형태소로 N/V 패턴 계산."""
        pattern = []
        for word in words:
            _, particle = self.morphology.strip(word)
            pattern.append("N" if particle else "V")
        return " ".join(pattern)

    # --- 학습 ---

    def learn(self):
        """후보 가설을 채택."""
        seen = set()
        unique_candidates = []
        for c in self._pending_candidates:
            key = c["pattern"]
            if key in seen:
                continue
            seen.add(key)
            unique_candidates.append(c)
        self._pending_candidates = []

        for cand in unique_candidates:
            pattern = cand["pattern"]
            existing = self.store.find_matching(
                kind="syntax_pattern",
                predicate=lambda c, p=pattern: c.get("pattern") == p,
                status=None,
            )
            if existing:
                continue

            self.store.add_hypothesis(
                kind="syntax_pattern",
                content={
                    "pattern": pattern,
                    "roles": cand["roles"],
                },
                created_from={
                    "source": "structural_observation",
                    "pattern": pattern,
                },
            )

        self._invalidate_patterns_cache()

    # --- 적용 ---

    def _get_active_patterns(self):
        if self._active_patterns_cache is None:
            hyps = self.store.find_matching(
                kind="syntax_pattern",
                predicate=lambda c: bool(c.get("pattern")),
                status="active",
            )
            self._active_patterns_cache = {
                h.content["pattern"]: h.content.get("roles")
                for h in hyps
            }
        return self._active_patterns_cache

    def _invalidate_patterns_cache(self):
        self._active_patterns_cache = None

    def match(self, sentence):
        """문장을 활성 가설과 매칭.

        반환: (pattern_str, roles_dict or None)
        """
        words = sentence.split()
        pattern = self._compute_pattern(words)
        patterns = self._get_active_patterns()
        return pattern, patterns.get(pattern)

    # --- 사용자 정정 ---

    def correct(self, sentence, roles):
        """사용자 정정: 이 문장의 역할은 roles."""
        words = sentence.split()
        pattern = self._compute_pattern(words)
        hyps = self.store.find_matching(
            kind="syntax_pattern",
            predicate=lambda c, p=pattern: c.get("pattern") == p,
            status=None,
        )
        if hyps:
            hyp = hyps[0]
            pid = self.store.record_prediction(
                hyp.id, {"pattern": pattern},
                {"roles": hyp.content.get("roles")},
            )
            is_correct = (hyp.content.get("roles") == roles)
            self.store.record_verdict(
                pid, correct=is_correct, source="user_correction",
                evidence={"expected": roles, "got": hyp.content.get("roles")},
            )
            if not is_correct:
                self.store.update_content(
                    hyp.id,
                    {"pattern": pattern, "roles": roles},
                )
                self.store.record_repair(
                    hyp.id, "replace",
                    hyp.content,
                    {"pattern": pattern, "roles": roles},
                    "user correction",
                )
        else:
            self.store.add_hypothesis(
                kind="syntax_pattern",
                content={"pattern": pattern, "roles": roles},
                created_from={"source": "user_correction", "pattern": pattern},
            )

        self._invalidate_patterns_cache()
        return {"pattern": pattern, "roles": roles}

    def report_fact_contradiction(self, sentence):
        """추출된 사실이 나중에 모순됨 → 해당 패턴 가설 suspect."""
        words = sentence.split()
        pattern = self._compute_pattern(words)
        hyps = self.store.find_matching(
            kind="syntax_pattern",
            predicate=lambda c, p=pattern: c.get("pattern") == p,
            status="active",
        )
        for hyp in hyps:
            pid = self.store.record_prediction(
                hyp.id, {"pattern": pattern},
                {"roles": hyp.content.get("roles")},
            )
            self.store.record_verdict(
                pid, correct=False, source="prediction_observation",
                evidence={"note": "extracted fact contradicted"},
            )
            self.store.update_status(hyp.id, "suspect")
            self.store.record_repair(
                hyp.id, "suspect", hyp.content, None,
                "extracted fact contradicted",
            )
        self._invalidate_patterns_cache()

    # --- 조회 ---

    @property
    def learned_patterns(self):
        hyps = self.store.find_matching(
            kind="syntax_pattern",
            predicate=lambda c: bool(c.get("pattern")),
            status="active",
        )
        return [(h.content["pattern"], 1) for h in hyps]

    @property
    def verb_position(self):
        """호환성: 활성 가설들의 동사 위치 중 첫 번째."""
        hyps = self.store.find_matching(
            kind="syntax_pattern",
            predicate=lambda c: (
                c.get("roles", {}).get("verb") is not None
            ),
            status="active",
        )
        if not hyps:
            return None
        return hyps[0].content["roles"].get("verb")

    @property
    def role_assignments(self):
        """호환성: 패턴 → 역할 딕셔너리."""
        hyps = self.store.find_matching(
            kind="syntax_pattern",
            predicate=lambda c: bool(c.get("pattern")),
            status="active",
        )
        return {
            h.content["pattern"]: h.content.get("roles")
            for h in hyps
        }

    def stats(self):
        hyps = self.store.find_hypotheses(kind="syntax_pattern")
        return {
            "total_hypotheses": len(hyps),
            "active": sum(1 for h in hyps if h.status == "active"),
            "suspect": sum(1 for h in hyps if h.status == "suspect"),
            "retired": sum(1 for h in hyps if h.status == "retired"),
            "learned_patterns": self.learned_patterns,
            "verb_position": self.verb_position,
            "role_assignments": self.role_assignments,
        }

    def close(self):
        if self._owns_store:
            self.store.close()