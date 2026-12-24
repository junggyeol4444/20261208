"""Aesthetic — 미적 판단 (균형, 조화, 대칭)."""


class AestheticEngine:
    """미학: 아름다움, 균형, 조화 판단."""

    def __init__(self, knowledge, graph):
        self.knowledge = knowledge
        self.graph = graph
        self.judgments = []

    def assess_balance(self, concept):
        """균형 평가: 개념의 상하위 균형."""
        ancestors = self.graph.get_ancestors(concept)
        descendants = self.graph.get_descendants(concept)
        facts = self.knowledge.query_facts(subject=concept)

        # 균형 점수: 상하위 비율 + 사실 밀도
        a_count = len(ancestors)
        d_count = len(descendants)
        f_count = len(facts)

        balance = 0.5
        if a_count > 0 and d_count > 0:
            ratio = min(a_count, d_count) / max(a_count, d_count)
            balance = 0.5 + ratio * 0.3
        if f_count >= 3:
            balance += 0.2

        return {
            "concept": concept,
            "balance": round(min(1.0, balance), 3),
            "ancestors": a_count,
            "descendants": d_count,
            "facts": f_count,
        }

    def assess_symmetry(self, concept_a, concept_b):
        """대칭 평가: 두 개념이 대칭적인가?"""
        a_anc = {c for c, _ in self.graph.get_ancestors(concept_a)}
        b_anc = {c for c, _ in self.graph.get_ancestors(concept_b)}
        a_desc = {c for c, _ in self.graph.get_descendants(concept_a)}
        b_desc = {c for c, _ in self.graph.get_descendants(concept_b)}

        common_anc = len(a_anc & b_anc)
        common_desc = len(a_desc & b_desc)
        total = len(a_anc | b_anc) + len(a_desc | b_desc)

        symmetry = (common_anc + common_desc) / max(1, total)
        return {
            "pair": [concept_a, concept_b],
            "symmetry": round(symmetry, 3),
            "common_ancestors": common_anc,
            "common_descendants": common_desc,
        }

    def assess_simplicity(self, concept):
        """간결성 평가: 개념이 단순한가?"""
        facts = self.knowledge.query_facts(subject=concept)
        ancestors = self.graph.get_ancestors(concept)
        # 단순 = 사실 적고 조상 적음
        simplicity = 1.0 / (1.0 + len(facts) * 0.2 + len(ancestors) * 0.1)
        return {
            "concept": concept,
            "simplicity": round(simplicity, 3),
            "facts": len(facts),
            "ancestors": len(ancestors),
        }

    def assess_harmony(self, concepts):
        """조화 평가: 여러 개념이 조화로운가?"""
        if len(concepts) < 2:
            return {"harmony": 1.0, "reason": "단일 개념"}

        # 개념 간 공통 조상 수
        common_anc = None
        for c in concepts:
            anc = {x for x, _ in self.graph.get_ancestors(c)}
            if common_anc is None:
                common_anc = anc
            else:
                common_anc &= anc

        harmony = min(1.0, len(common_anc or set()) / max(1, len(concepts)))
        return {
            "concepts": concepts,
            "harmony": round(harmony, 3),
            "common_ancestors": list(common_anc or set())[:5],
        }

    def judge(self, concept):
        """종합 미적 판단."""
        balance = self.assess_balance(concept)
        simplicity = self.assess_simplicity(concept)

        score = (balance["balance"] + simplicity["simplicity"]) / 2
        judgment = {
            "concept": concept,
            "score": round(score, 3),
            "balance": balance,
            "simplicity": simplicity,
            "verdict": "아름답다" if score >= 0.7 else (
                "괜찮다" if score >= 0.4 else "복잡하다"
            ),
        }
        self.judgments.append(judgment)
        return judgment

    def stats(self):
        return {
            "total_judgments": len(self.judgments),
            "recent": self.judgments[-1] if self.judgments else None,
        }