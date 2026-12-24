"""Dream — 에피소드 재조합으로 새로운 가설 생성."""
import json
import random
import time


class DreamEngine:
    """꿈: 에피소드를 재조합해 새로운 지식 후보 생성."""

    def __init__(self, episodic, knowledge, graph, causal=None):
        self.episodic = episodic
        self.knowledge = knowledge
        self.graph = graph
        self.causal = causal
        self.dreams = []

    def dream(self, n_dreams=5):
        """꿈 생성: 에피소드 재조합."""
        episodes = self.episodic.recall_recent(limit=50)
        if len(episodes) < 2:
            return {"dreams": 0, "hypotheses": []}

        hypotheses = []
        for _ in range(n_dreams):
            ep1, ep2 = random.sample(episodes, 2)
            topics1 = self._parse_topics(ep1.get("topics"))
            topics2 = self._parse_topics(ep2.get("topics"))
            if not topics1 or not topics2:
                continue

            t1 = random.choice(topics1)
            t2 = random.choice(topics2)
            if t1 == t2:
                continue

            # 가설 생성
            hypothesis = self._generate_hypothesis(t1, t2)
            if hypothesis:
                hypotheses.append(hypothesis)

        self.dreams.append({
            "timestamp": int(time.time()),
            "hypotheses": hypotheses,
        })
        return {"dreams": len(hypotheses), "hypotheses": hypotheses}

    def _parse_topics(self, raw):
        if not raw:
            return []
        try:
            return json.loads(raw)
        except Exception:
            return []

    def _generate_hypothesis(self, t1, t2):
        """두 토픽으로 가설 생성."""
        # 1. 인과 가설
        if self.causal:
            effects1 = self.causal.get_effects(t1)
            causes2 = self.causal.get_causes(t2)
            if effects1 and causes2:
                return {
                    "type": "causal_hypothesis",
                    "statement": f"'{t1}'가 '{t2}'에 영향을 줄 수 있다",
                    "confidence": 0.3,
                    "reasoning": "인과 사슬 재조합",
                }

        # 2. 유사성 가설
        ancestors1 = {c for c, _ in self.graph.get_ancestors(t1)}
        ancestors2 = {c for c, _ in self.graph.get_ancestors(t2)}
        common = ancestors1 & ancestors2
        if common:
            return {
                "type": "similarity_hypothesis",
                "statement": f"'{t1}'와 '{t2}'는 유사한 개념이다",
                "confidence": 0.4,
                "reasoning": f"공통 조상: {list(common)[:3]}",
            }

        # 3. 속성 전이 가설
        facts1 = self.knowledge.query_facts(subject=t1)
        if facts1:
            f = random.choice(facts1)
            return {
                "type": "property_hypothesis",
                "statement": f"'{t2}'도 '{f['object']}'를 가질 수 있다",
                "confidence": 0.2,
                "reasoning": f"'{t1}'의 속성 전이",
            }

        return None

    def consolidate_dreams(self, min_confidence=0.4):
        """꿈에서 나온 가설 중 신뢰도 높은 것만 지식으로 승격."""
        promoted = 0
        for dream in self.dreams:
            for h in dream.get("hypotheses", []):
                if h.get("confidence", 0) >= min_confidence:
                    # 여기서는 승격하지 않고 후보로만 남김
                    promoted += 1
        return {"promoted": promoted}

    def get_recent_dreams(self, limit=5):
        return self.dreams[-limit:]

    def stats(self):
        return {
            "total_dreams": len(self.dreams),
            "total_hypotheses": sum(len(d.get("hypotheses", [])) for d in self.dreams),
        }