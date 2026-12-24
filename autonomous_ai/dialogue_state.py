"""Dialogue state — 대화 맥락 추적, 지시어 해결."""
import re
from collections import deque


class DialogueState:
    """대화 맥락 관리."""

    def __init__(self, max_turns=20):
        self.max_turns = max_turns
        self.turns = deque(maxlen=max_turns)
        self.mentioned_entities = deque(maxlen=10)

    def add_turn(self, user_text, jarvis_text):
        """턴 추가 + 엔티티 추출."""
        self.turns.append({
            "user": user_text,
            "jarvis": jarvis_text,
        })
        entities = re.findall(r"[가-힣A-Za-z]{2,}", user_text)
        for e in entities:
            if e not in self.mentioned_entities:
                self.mentioned_entities.append(e)

    def resolve_pronoun(self, text):
        """지시어 해결: '그거', '아까 그거' → 실제 엔티티."""
        pronouns = ["아까 그거", "그거", "그것", "이거", "이것", "저거", "저것"]
        for p in pronouns:
            if p in text and self.mentioned_entities:
                resolved = self.mentioned_entities[-1]
                return text.replace(p, resolved), resolved
        return text, None

    def get_context(self, n=3):
        """최근 n턴 컨텍스트."""
        return list(self.turns)[-n:]

    def get_topic(self):
        """현재 주제."""
        if self.turns:
            last = self.turns[-1]["user"]
            words = re.findall(r"[가-힣A-Za-z]{2,}", last)
            if words:
                return words[0]
        return None

    def stats(self):
        return {
            "turns": len(self.turns),
            "mentioned_entities": list(self.mentioned_entities),
            "current_topic": self.get_topic(),
        }