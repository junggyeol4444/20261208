"""Creativity — 새로운 아이디어 조합."""
import random
import time


class CreativityEngine:
    """창의성: 지식 요소를 새롭게 조합."""

    def __init__(self, knowledge, graph, causal=None, analogy=None):
        self.knowledge = knowledge
        self.graph = graph
        self.causal = causal
        self.analogy = analogy
        self.creations = []

    def combine(self, concept_a, concept_b):
        """두 개념을 조합해 새 아이디어 생성."""
        facts_a = self.knowledge.query_facts(subject=concept_a)
        facts_b = self.knowledge.query_facts(subject=concept_b)

        if not facts_a and not facts_b:
            return None

        ideas = []

        # 1. 속성 조합
        props_a = [f["object"] for f in facts_a if f["predicate"] == "has"]
        props_b = [f["object"] for f in facts_b if f["predicate"] == "has"]
        if props_a and props_b:
            ideas.append({
                "type": "property_combination",
                "idea": f"{concept_a}와 {concept_b}를 합치면 "
                        f"{props_a[0]}와 {props_b[0]}을 모두 가진다",
                "confidence": 0.4,
            })

        # 2. 인과 조합
        if self.causal:
            effects_a = self.causal.get_effects(concept_a)
            causes_b = self.causal.get_causes(concept_b)
            if effects_a and causes_b:
                ideas.append({
                    "type": "causal_combination",
                    "idea": f"{concept_a}가 {concept_b}에 영향을 준다",
                    "confidence": 0.3,
                })

        # 3. 유추 조합
        if self.analogy:
            similar = self.analogy.find_similar_concepts(concept_a, limit=3)
            if similar:
                ideas.append({
                    "type": "analogical_combination",
                    "idea": f"{concept_a}는 {similar[0]['concept']}와 유사하다",
                    "confidence": 0.5,
                })

        if not ideas:
            return None

        creation = {
            "concepts": [concept_a, concept_b],
            "ideas": ideas,
            "timestamp": int(time.time()),
        }
        self.creations.append(creation)
        return creation

    def brainstorm(self, topic, n_ideas=5):
        """브레인스토밍: 주제 관련 아이디어 생성."""
        related = []
        # 관련 개념 수집
        ancestors = self.graph.get_ancestors(topic)
        descendants = self.graph.get_descendants(topic)
        for c, _ in ancestors[:3]:
            related.append(c)
        for c, _ in descendants[:3]:
            related.append(c)

        if not related:
            # 지식베이스에서 관련 개념
            facts = self.knowledge.query_facts(subject=topic)
            for f in facts[:5]:
                related.append(f["object"])

        ideas = []
        for r in related[:n_ideas]:
            combo = self.combine(topic, r)
            if combo:
                ideas.extend(combo["ideas"])

        return {
            "topic": topic,
            "ideas": ideas[:n_ideas],
            "count": len(ideas),
        }

    def random_combination(self, n=3):
        """무작위 개념 조합."""
        rows = self.knowledge.conn.execute(
            "SELECT DISTINCT subject FROM facts LIMIT 100"
        ).fetchall()
        concepts = [r["subject"] for r in rows]
        if len(concepts) < 2:
            return []

        results = []
        for _ in range(n):
            a, b = random.sample(concepts, 2)
            combo = self.combine(a, b)
            if combo:
                results.append(combo)
        return results

    def stats(self):
        return {
            "total_creations": len(self.creations),
            "recent": self.creations[-1] if self.creations else None,
        }