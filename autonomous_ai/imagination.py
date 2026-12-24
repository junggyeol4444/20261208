"""Imagination — 가상 시나리오 생성."""
import random
import time


class ImaginationEngine:
    """상상: 현실에 없는 시나리오 생성."""

    def __init__(self, knowledge, graph, causal=None, world=None):
        self.knowledge = knowledge
        self.graph = graph
        self.causal = causal
        self.world = world
        self.scenarios = []

    def imagine(self, premise, n_steps=3):
        """가상 시나리오 생성."""
        scenario = {
            "premise": premise,
            "steps": [],
            "timestamp": int(time.time()),
        }

        current = premise
        for i in range(n_steps):
            next_event = self._predict_next(current)
            if not next_event:
                break
            scenario["steps"].append({
                "step": i + 1,
                "event": next_event["event"],
                "confidence": next_event["confidence"],
                "reasoning": next_event["reasoning"],
            })
            current = next_event["event"]

        self.scenarios.append(scenario)
        return scenario

    def _predict_next(self, current):
        """다음 사건 예측."""
        # 1. 인과 사슬
        if self.causal:
            effects = self.causal.get_effects(current)
            if effects:
                top = effects[0]
                return {
                    "event": top["effect"],
                    "confidence": top["strength"],
                    "reasoning": "인과 관계",
                }

        # 2. 지식베이스
        facts = self.knowledge.query_facts(subject=current)
        if facts:
            f = random.choice(facts)
            return {
                "event": f["object"],
                "confidence": f.get("confidence", 0.5),
                "reasoning": f"사실: {f['predicate']}",
            }

        # 3. 세계 모델
        if self.world:
            physical = self.world.query_physical(current)
            if physical and physical.get("causes"):
                return {
                    "event": physical["causes"][0],
                    "confidence": 0.6,
                    "reasoning": "물리적 상식",
                }

        return None

    def what_if(self, condition, outcome):
        """반사실적 상상: '만약 X라면 Y일까?'"""
        # 인과 그래프에서 확인
        if self.causal:
            chain = self.causal.trace_chain(condition)
            for item in chain:
                if item["effect"] == outcome:
                    return {
                        "possible": True,
                        "confidence": item["confidence"],
                        "reasoning": f"{condition} → ... → {outcome}",
                    }

        # 지식베이스에서 확인
        facts = self.knowledge.query_facts(subject=condition, obj=outcome)
        if facts:
            return {
                "possible": True,
                "confidence": facts[0].get("confidence", 0.5),
                "reasoning": "직접 사실",
            }

        return {
            "possible": None,
            "confidence": 0.0,
            "reasoning": "알 수 없음",
        }

    def create_hypothetical(self, concept_a, concept_b):
        """가상 개념 조합."""
        # 두 개념의 속성을 합친 새 개념
        facts_a = self.knowledge.query_facts(subject=concept_a)
        facts_b = self.knowledge.query_facts(subject=concept_b)

        props_a = [f["object"] for f in facts_a if f["predicate"] == "has"]
        props_b = [f["object"] for f in facts_b if f["predicate"] == "has"]

        if not props_a and not props_b:
            return None

        hypothetical = {
            "name": f"{concept_a}-{concept_b}",
            "properties": list(set(props_a + props_b)),
            "description": f"{concept_a}와 {concept_b}의 속성을 합친 가상의 개념",
            "confidence": 0.3,
        }
        return hypothetical

    def get_recent_scenarios(self, limit=5):
        return self.scenarios[-limit:]

    def stats(self):
        return {
            "total_scenarios": len(self.scenarios),
            "recent": self.scenarios[-1] if self.scenarios else None,
        }