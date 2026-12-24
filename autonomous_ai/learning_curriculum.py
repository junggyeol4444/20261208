"""Learning curriculum — 쉬운 것부터 어려운 것 순서로 학습."""
import time
from collections import defaultdict


class LearningCurriculum:
    """학습 커리큘럼: 난이도 기반 학습 순서."""

    def __init__(self, knowledge, graph, curiosity=None):
        self.knowledge = knowledge
        self.graph = graph
        self.curiosity = curiosity
        self.mastery = defaultdict(float)  # concept -> 0..1
        self.learning_history = []

    def assess_difficulty(self, concept):
        """개념의 난이도 평가 (0=쉬움, 1=어려움)."""
        # 1. 지식 밀도 (많은 사실 = 쉬움)
        facts = self.knowledge.query_facts(subject=concept)
        fact_count = len(facts)

        # 2. 조상 수 (많은 조상 = 더 추상적 = 어려움)
        ancestors = self.graph.get_ancestors(concept)
        ancestor_count = len(ancestors)

        # 3. 자손 수 (많은 자손 = 더 구체적 = 쉬움)
        descendants = self.graph.get_descendants(concept)
        descendant_count = len(descendants)

        # 난이도 계산
        difficulty = 0.5
        if fact_count > 5:
            difficulty -= 0.2
        if fact_count == 0:
            difficulty += 0.3
        if ancestor_count > 3:
            difficulty += 0.2
        if descendant_count > 3:
            difficulty -= 0.1

        return max(0.0, min(1.0, difficulty))

    def get_next_to_learn(self, limit=5):
        """다음에 배울 개념 추천."""
        if not self.curiosity:
            return []

        gaps = self.curiosity.find_gaps(limit=20)
        scored = []
        for gap in gaps:
            concept = gap.get("concept") or gap.get("subject") or ""
            if not concept:
                continue
            difficulty = self.assess_difficulty(concept)
            mastery = self.mastery.get(concept, 0.0)
            # 쉬운 것 + 마스터 안 된 것 우선
            score = (1.0 - difficulty) * 0.6 + (1.0 - mastery) * 0.4
            scored.append({
                "concept": concept,
                "difficulty": round(difficulty, 3),
                "mastery": round(mastery, 3),
                "priority": round(score, 3),
                "question": gap.get("question", ""),
            })

        scored.sort(key=lambda x: -x["priority"])
        return scored[:limit]

    def update_mastery(self, concept, correct):
        """학습 결과로 마스터리 업데이트."""
        old = self.mastery.get(concept, 0.0)
        if correct:
            new = min(1.0, old + 0.2)
        else:
            new = max(0.0, old - 0.1)
        self.mastery[concept] = new
        self.learning_history.append({
            "concept": concept,
            "correct": correct,
            "old_mastery": round(old, 3),
            "new_mastery": round(new, 3),
            "timestamp": int(time.time()),
        })
        return new

    def get_weak_concepts(self, limit=5):
        """약한 개념 (마스터리 낮은 것)."""
        weak = [
            {"concept": c, "mastery": round(m, 3)}
            for c, m in self.mastery.items() if m < 0.5
        ]
        weak.sort(key=lambda x: x["mastery"])
        return weak[:limit]

    def get_strong_concepts(self, limit=5):
        """강한 개념 (마스터리 높은 것)."""
        strong = [
            {"concept": c, "mastery": round(m, 3)}
            for c, m in self.mastery.items() if m >= 0.7
        ]
        strong.sort(key=lambda x: -x["mastery"])
        return strong[:limit]

    def stats(self):
        return {
            "total_concepts": len(self.mastery),
            "avg_mastery": round(
                sum(self.mastery.values()) / max(1, len(self.mastery)), 3
            ),
            "weak_count": len(self.get_weak_concepts(limit=100)),
            "strong_count": len(self.get_strong_concepts(limit=100)),
        }