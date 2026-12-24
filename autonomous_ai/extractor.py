"""사실 추출기.

학습된 형태소와 구문을 사용. 하드코딩된 패턴 없음.
신뢰도는 설정 가능.
"""
from .morphology import MorphologyLearner
from .syntax import SyntaxLearner


class FactExtractor:
    """학습된 형태소와 구문을 사용하는 사실 추출기."""

    def __init__(self, morphology, syntax, default_confidence=0.7):
        self.morphology = morphology
        self.syntax = syntax
        self.default_confidence = default_confidence

    def extract(self, sentence):
        """문장에서 사실 추출.

        반환: (subject, predicate, object, confidence) 튜플 리스트.
        """
        if not sentence or len(sentence.split()) < 2:
            return []

        pattern_str, roles = self.syntax.match(sentence)
        if not roles:
            return []

        words = sentence.split()
        if len(words) <= max(roles.values()):
            return []

        stems = []
        for word in words:
            stem, _ = self.morphology.strip(word)
            stems.append(stem)

        subject = stems[roles["arg0"]]
        verb = stems[roles["verb"]]

        if not subject or not verb:
            return []

        # arg1 있으면 3-tuple
        if "arg1" in roles:
            obj = stems[roles["arg1"]]
            if obj:
                return [(subject, verb, obj, self.default_confidence)]

        # arg1 없으면 스킵 (copula 처리는 나중에)
        return []

    def extract_batch(self, sentences):
        """여러 문장에서 사실 추출."""
        all_facts = []
        for sent in sentences:
            all_facts.extend(self.extract(sent))
        return all_facts