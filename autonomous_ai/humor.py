"""Humor — 유머 이해 (부조화 이론)."""


class HumorEngine:
    """유머: 부조화(incongruity) 감지."""

    def __init__(self, knowledge, graph):
        self.knowledge = knowledge
        self.graph = graph
        self.jokes = []

    def is_incongruous(self, setup, punchline):
        """설정과 펀치라인이 부조화인지 판단."""
        # 1. 설정과 펀치라인이 다른 카테고리인가?
        setup_ancestors = {c for c, _ in self.graph.get_ancestors(setup)}
        punch_ancestors = {c for c, _ in self.graph.get_ancestors(punchline)}

        if setup_ancestors and punch_ancestors:
            common = setup_ancestors & punch_ancestors
            if not common:
                return {
                    "incongruous": True,
                    "reason": "서로 다른 카테고리",
                    "score": 0.7,
                }

        # 2. 설정과 펀치라인이 반대인가?
        setup_facts = self.knowledge.query_facts(subject=setup)
        punch_facts = self.knowledge.query_facts(subject=punchline)
        # 모순 관계 확인
        for sf in setup_facts:
            for pf in punch_facts:
                if (sf["predicate"] == "is" and pf["predicate"] == "is-not"
                        and sf["object"] == pf["object"]):
                    return {
                        "incongruous": True,
                        "reason": "반대 관계",
                        "score": 0.9,
                    }

        return {"incongruous": False, "reason": "부조화 없음", "score": 0.0}

    def understand_joke(self, setup, punchline):
        """농담 이해."""
        inc = self.is_incongruous(setup, punchline)
        if not inc["incongruous"]:
            return {
                "understood": False,
                "reason": "부조화 감지 안 됨",
            }

        joke = {
            "setup": setup,
            "punchline": punchline,
            "incongruity": inc,
            "understood": True,
        }
        self.jokes.append(joke)
        return joke

    def generate_pun(self, concept):
        """말장난 생성 (간단)."""
        # 유사한 발음/개념 찾기
        facts = self.knowledge.query_facts(subject=concept)
        if not facts:
            return None

        # 반대 개념으로 펀치라인
        for f in facts:
            if f["predicate"] == "is":
                opposite = self.knowledge.query_facts(
                    subject=concept, predicate="is-not", obj=f["object"]
                )
                if opposite:
                    return {
                        "setup": f"{concept}는 {f['object']}이다",
                        "punchline": f"아니, {f['object']}가 아니야",
                        "type": "contradiction_pun",
                    }

        return None

    def detect_absurdity(self, statement):
        """황당함 감지."""
        # 자기 모순 확인
        contradictions = self.knowledge.find_contradictions()
        for c in contradictions:
            if c["subject"] in statement:
                return {
                    "absurd": True,
                    "reason": f"{c['subject']}에 모순이 있음",
                }
        return {"absurd": False}

    def stats(self):
        return {
            "total_jokes": len(self.jokes),
            "recent": self.jokes[-1] if self.jokes else None,
        }