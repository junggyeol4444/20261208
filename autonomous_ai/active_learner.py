"""Active learner — 가설 기반 사용자 발화 학습 + 정정 처리.

기존(하드코딩): 어미 리스트, 정규식 패턴
신규(가설):
- 정정 마커 가설: "단어 W는 정정 표지"
- copula 가설: "서술어 W는 관계 R을 표현"
- 사실 추출은 FactExtractor에 위임
"""
from .hypothesis import (
    HypothesisStore, LearningLoop, Predictor, Verifier,
    DirectBlameAssigner, Repairer,
)


class CorrectionMarkerPredictor(Predictor):
    """가설 "단어 W는 정정 표지"를 발화에 적용."""

    def predict(self, hypothesis, input_data):
        text = input_data.get("text", "")
        if not text:
            return None
        word = hypothesis.content.get("word")
        if not word:
            return None
        if word not in text:
            return None
        return {"word": word, "is_correction": True, "applies": True}


class CorrectionMarkerVerifier(Verifier):
    """예측 검증."""

    def verify(self, prediction, observation):
        obs_type = observation.get("type")
        if obs_type == "user_correction":
            return {
                "correct": bool(observation.get("is_correction", False)),
                "evidence": {"note": "user correction"},
            }
        return {"correct": True, "evidence": None}


class CorrectionMarkerRepairer(Repairer):
    """실패한 가설 수정."""

    def repair(self, culprit, failure_context):
        obs = failure_context.get("observation", {})
        obs_type = obs.get("type")
        actions = []
        if obs_type == "user_correction" and not obs.get("is_correction", False):
            actions.append({
                "action": "retire",
                "reason": "user correction: not a correction marker",
            })
        return actions


class CopulaPredictor(Predictor):
    """가설 "서술어 W는 관계 R을 표현"을 입력에 적용."""

    def predict(self, hypothesis, input_data):
        verb = input_data.get("verb")
        if not verb:
            return None
        if verb != hypothesis.content.get("word"):
            return None
        return {
            "word": verb,
            "relation": hypothesis.content.get("relation"),
            "applies": True,
        }


class CopulaVerifier(Verifier):
    """예측 검증."""

    def verify(self, prediction, observation):
        obs_type = observation.get("type")
        if obs_type == "user_correction":
            return {
                "correct": (
                    observation.get("relation") == prediction.get("relation")
                ),
                "evidence": {
                    "expected": observation.get("relation"),
                    "got": prediction.get("relation"),
                },
            }
        return {"correct": True, "evidence": None}


class CopulaRepairer(Repairer):
    """실패한 가설 수정."""

    def repair(self, culprit, failure_context):
        obs = failure_context.get("observation", {})
        obs_type = obs.get("type")
        actions = []
        if obs_type == "user_correction":
            expected = obs.get("relation")
            word = culprit.content.get("word")
            if expected and expected != culprit.content.get("relation"):
                actions.append({
                    "action": "retire",
                    "reason": f"user correction: '{word}' is {expected}",
                })
                actions.append({
                    "action": "spawn",
                    "new_hypotheses": [{
                        "kind": "copula",
                        "content": {"word": word, "relation": expected},
                    }],
                    "reason": f"new relation for '{word}'",
                })
        return actions


class ActiveLearner:
    """가설 기반 사용자 발화 학습기."""

    def __init__(self, knowledge, graph, morphology, syntax, extractor,
                 causal=None, belief_revision=None,
                 question_learner=None, hypothesis_store=None, **kwargs):
        self.knowledge = knowledge
        self.graph = graph
        self.morphology = morphology
        self.syntax = syntax
        self.extractor = extractor
        self.causal = causal
        self.belief_revision = belief_revision
        self.question_learner = question_learner
        self.store = hypothesis_store or HypothesisStore("hypotheses.db")
        self._owns_store = hypothesis_store is None
        self.correction_loop = LearningLoop(
            self.store,
            CorrectionMarkerPredictor(),
            CorrectionMarkerVerifier(),
            DirectBlameAssigner(),
            CorrectionMarkerRepairer(),
        )
        self.copula_loop = LearningLoop(
            self.store,
            CopulaPredictor(),
            CopulaVerifier(),
            DirectBlameAssigner(),
            CopulaRepairer(),
        )
        self._init_seed_hypotheses()

    def _init_seed_hypotheses(self):
        """씨앗 가설 초기화 (사용자 정정으로 수정 가능)."""
        seed_markers = ["아니", "틀렸", "정정", "다시"]
        for word in seed_markers:
            existing = self.store.find_matching(
                kind="correction_marker",
                predicate=lambda c, w=word: c.get("word") == w,
                status=None,
            )
            if existing:
                continue
            self.store.add_hypothesis(
                kind="correction_marker",
                content={"word": word},
                created_from={"source": "seed_hypothesis"},
            )

        seed_copulas = {
            "이야": "is",
            "이다": "is",
            "입니다": "is",
            "아니야": "is-not",
            "아니다": "is-not",
            "아니에요": "is-not",
            "가지고": "has",
            "일으켜": "causes",
            "일으킨다": "causes",
        }
        for word, relation in seed_copulas.items():
            existing = self.store.find_matching(
                kind="copula",
                predicate=lambda c, w=word: c.get("word") == w,
                status=None,
            )
            if existing:
                continue
            self.store.add_hypothesis(
                kind="copula",
                content={"word": word, "relation": relation},
                created_from={"source": "seed_hypothesis"},
            )

    def _get_correction_markers(self):
        hyps = self.store.find_matching(
            kind="correction_marker",
            predicate=lambda c: bool(c.get("word")),
            status="active",
        )
        return [h.content["word"] for h in hyps]

    def _get_copula_map(self):
        hyps = self.store.find_matching(
            kind="copula",
            predicate=lambda c: bool(c.get("word")),
            status="active",
        )
        return {
            h.content["word"]: h.content["relation"] for h in hyps
        }

    def _map_predicate(self, verb):
        """서술어를 관계로 매핑."""
        copula_map = self._get_copula_map()
        for word, relation in copula_map.items():
            if word in verb:
                return relation
        return verb

    def is_question(self, text):
        if self.question_learner is not None:
            return self.question_learner.is_question(text)
        return text.strip().endswith("?")

    def is_correction(self, text):
        markers = self._get_correction_markers()
        return any(m in text for m in markers)

    def is_statement(self, text):
        text = text.strip()
        if not text:
            return False
        if self.is_question(text):
            return False
        if self.is_correction(text):
            return False
        facts = self.extractor.extract(text)
        return len(facts) > 0

    def _add_fact(self, subject, predicate, obj, source, confidence):
        if self.belief_revision:
            return self.belief_revision.revise(
                subject, predicate, obj,
                source=source, confidence=confidence,
            )
        self.knowledge.add_fact(
            subject, predicate, obj,
            source=source, confidence=confidence,
        )
        return {"action": "added"}

    def learn_from_user(self, text):
        text = text.strip()
        if not text:
            return {"learned": 0, "facts": []}
        learned = []

        facts = self.extractor.extract(text)
        for subject, verb, obj, conf in facts:
            predicate = self._map_predicate(verb)
            self._add_fact(subject, predicate, obj, "user", conf)
            if predicate == "is":
                self.graph.add_relation(
                    subject, "is-a", obj,
                    confidence=conf, source="user",
                )
            elif predicate == "has":
                self.graph.add_relation(
                    subject, "has", obj,
                    confidence=conf, source="user",
                )
            elif predicate == "causes" and self.causal is not None:
                self.causal.add_causal(
                    subject, obj, strength=conf, source="user",
                )
            learned.append({
                "type": predicate,
                "subject": subject,
                "object": obj,
            })

        return {"learned": len(learned), "facts": learned}

    def handle_correction(self, text):
        text = text.strip()
        if not text:
            return {"corrected": False, "message": "알았어."}

        facts = self.extractor.extract(text)
        if not facts:
            return {
                "corrected": False,
                "message": "알았어. 정정할게.",
            }

        corrected = []
        for subject, verb, obj, conf in facts:
            predicate = self._map_predicate(verb)
            if predicate == "is-not":
                self.knowledge.conn.execute(
                    """UPDATE facts SET confidence = confidence * 0.3
                       WHERE subject = ? AND predicate = 'is' AND object = ?""",
                    (subject, obj),
                )
                self.knowledge.conn.commit()
                self._add_fact(
                    subject, "is-not", obj, "user_correction", 0.95,
                )
                corrected.append({
                    "subject": subject,
                    "object": obj,
                    "action": "is-not",
                })
            else:
                self._add_fact(
                    subject, predicate, obj,
                    "user_correction", 0.95,
                )
                corrected.append({
                    "subject": subject,
                    "predicate": predicate,
                    "object": obj,
                    "action": "corrected",
                })

        if corrected:
            first = corrected[0]
            if "predicate" in first:
                message = (
                    f"알았어. '{first['subject']}'는 "
                    f"'{first['object']}'구나."
                )
            else:
                message = (
                    f"알았어. '{first['subject']}'는 "
                    f"'{first['object']}'가 아닌 거구나."
                )
            return {
                "corrected": True,
                "facts": corrected,
                "message": message,
            }
        return {"corrected": False, "message": "알았어. 정정할게."}

    def correct_correction_marker(self, word, is_marker):
        """사용자 정정: 이 단어는 정정 표지다/아니다."""
        hyps = self.store.find_matching(
            kind="correction_marker",
            predicate=lambda c, w=word: c.get("word") == w,
            status="active",
        )
        if hyps:
            records = self.correction_loop.predict(hyps, {"text": word})
            self.correction_loop.observe(
                records,
                {"type": "user_correction", "is_correction": is_marker},
                source="user_correction",
            )
        elif is_marker:
            self.store.add_hypothesis(
                kind="correction_marker",
                content={"word": word},
                created_from={"source": "user_correction"},
            )
        return {"corrected": True}

    def correct_copula(self, word, relation):
        """사용자 정정: 이 서술어는 relation을 표현한다."""
        hyps = self.store.find_matching(
            kind="copula",
            predicate=lambda c, w=word: c.get("word") == w,
            status="active",
        )
        if hyps:
            records = self.copula_loop.predict(hyps, {"verb": word})
            self.copula_loop.observe(
                records,
                {"type": "user_correction", "relation": relation},
                source="user_correction",
            )
        else:
            self.store.add_hypothesis(
                kind="copula",
                content={"word": word, "relation": relation},
                created_from={"source": "user_correction"},
            )
        return {"corrected": True}

    def stats(self):
        markers = self.store.find_hypotheses(kind="correction_marker")
        copulas = self.store.find_hypotheses(kind="copula")
        return {
            "correction_markers": {
                "total": len(markers),
                "active": sum(1 for h in markers if h.status == "active"),
            },
            "copulas": {
                "total": len(copulas),
                "active": sum(1 for h in copulas if h.status == "active"),
            },
        }

    def close(self):
        if self._owns_store:
            self.store.close()