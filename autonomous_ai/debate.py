"""Debate — 반론 생성 및 토론."""
import time


class DebateEngine:
    """토론: 주장에 대한 찬반 논거 생성."""

    def __init__(self, knowledge, graph, inference, causal=None,
                 values=None, metacognition=None):
        self.knowledge = knowledge
        self.graph = graph
        self.inference = inference
        self.causal = causal
        self.values = values
        self.metacognition = metacognition
        self.debates = []

    def argue_for(self, claim):
        """주장 찬성 논거."""
        concepts = self._extract_concepts(claim)
        arguments = []

        for c in concepts:
            # 1. 사실 기반
            facts = self.knowledge.query_facts(subject=c)
            for f in facts[:3]:
                arguments.append({
                    "type": "fact",
                    "argument": f"{f['subject']}는 {f['object']}이다",
                    "confidence": f.get("confidence", 0.5),
                })

            # 2. 인과 기반
            if self.causal:
                effects = self.causal.get_effects(c)
                for e in effects[:2]:
                    arguments.append({
                        "type": "causal",
                        "argument": f"{c}는 {e['effect']}를 일으킨다",
                        "confidence": e["strength"],
                    })

            # 3. 유추
            ancestors = self.graph.get_ancestors(c)
            for anc, conf, _ in ancestors[:2]:
                arguments.append({
                    "type": "inheritance",
                    "argument": f"{c}는 {anc}의 일종이다",
                    "confidence": conf,
                })

        return {
            "claim": claim,
            "stance": "for",
            "arguments": arguments[:5],
        }

    def argue_against(self, claim):
        """주장 반대 논거."""
        concepts = self._extract_concepts(claim)
        arguments = []

        for c in concepts:
            # 1. 모순 찾기
            contradictions = self.knowledge.find_contradictions()
            for contra in contradictions:
                if contra["subject"] == c:
                    arguments.append({
                        "type": "contradiction",
                        "argument": f"{c}에 모순이 있다: {contra['object']}",
                        "confidence": 0.7,
                    })

            # 2. 반대 사실
            facts = self.knowledge.query_facts(subject=c, predicate="is-not")
            for f in facts[:2]:
                arguments.append({
                    "type": "counter_fact",
                    "argument": f"{c}는 {f['object']}가 아니다",
                    "confidence": f.get("confidence", 0.5),
                })

            # 3. 낮은 신뢰도 지적
            facts = self.knowledge.query_facts(subject=c)
            for f in facts:
                if f.get("confidence", 0.5) < 0.4:
                    arguments.append({
                        "type": "low_confidence",
                        "argument": f"{f['subject']}가 {f['object']}라는 것은 불확실하다",
                        "confidence": 0.4,
                    })

            # 4. 반대 인과
            if self.causal:
                causes = self.causal.get_causes(c)
                for cause in causes[:2]:
                    arguments.append({
                        "type": "alternative_cause",
                        "argument": f"{c}는 {cause['cause']} 때문일 수도 있다",
                        "confidence": cause["strength"],
                    })

        return {
            "claim": claim,
            "stance": "against",
            "arguments": arguments[:5],
        }

    def debate(self, claim):
        """양측 논거 종합."""
        for_args = self.argue_for(claim)
        against_args = self.argue_against(claim)

        # 각 측 신뢰도 합
        for_score = sum(a.get("confidence", 0.5) for a in for_args["arguments"])
        against_score = sum(a.get("confidence", 0.5) for a in against_args["arguments"])

        verdict = "neutral"
        if for_score > against_score * 1.3:
            verdict = "likely_true"
        elif against_score > for_score * 1.3:
            verdict = "likely_false"

        result = {
            "claim": claim,
            "for_arguments": for_args["arguments"],
            "against_arguments": against_args["arguments"],
            "for_score": round(for_score, 3),
            "against_score": round(against_score, 3),
            "verdict": verdict,
            "timestamp": int(time.time()),
        }
        self.debates.append(result)
        return result

    def _extract_concepts(self, text):
        import re
        words = re.findall(r"[가-힣A-Za-z]{2,}", text)
        stopwords = {"이다", "한다", "하는", "있는", "없는", "그리고", "하지만",
                     "그러나", "또는", "그래서"}
        return [w for w in words if w not in stopwords][:3]

    def stats(self):
        return {
            "total_debates": len(self.debates),
            "recent": self.debates[-1] if self.debates else None,
        }