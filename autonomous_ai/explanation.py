"""Explanation generation — 추론 과정 설명."""
from .nlg import RuleBasedNLG


class ExplanationEngine:
    """왜 그렇게 생각했는지 설명."""

    def __init__(self, knowledge, graph, inference, causal=None, nlg=None):
        self.knowledge = knowledge
        self.graph = graph
        self.inference = inference
        self.causal = causal
        self.nlg = nlg or RuleBasedNLG()

    def explain_fact(self, subject, predicate, obj):
        direct = self.knowledge.query_facts(subject=subject, predicate=predicate, obj=obj)
        if direct:
            f = direct[0]
            return {
                "type": "direct",
                "explanation": f"'{subject}'가 '{obj}'인 것은 직접 저장된 사실이야. "
                               f"(출처: {f.get('source', 'unknown')}, 신뢰도: {f.get('confidence', 0.5)})",
                "confidence": f.get("confidence", 0.5),
                "source": f.get("source"),
            }

        if predicate == "has":
            for ancestor, conf, depth in self.graph.get_ancestors(subject):
                anc_has = self.knowledge.query_relations(
                    concept_a=ancestor, relation="has", concept_b=obj
                )
                if anc_has:
                    return {
                        "type": "inherited",
                        "explanation": f"'{subject}'는 '{ancestor}'의 일종이고, "
                                       f"'{ancestor}'는 '{obj}'를 가지고 있어. "
                                       f"그래서 '{subject}'도 '{obj}'를 가져.",
                        "confidence": conf * anc_has[0]["confidence"],
                        "chain": [subject, ancestor, obj],
                    }

        if predicate == "is":
            for ancestor, conf, depth in self.graph.get_ancestors(subject):
                if ancestor == obj:
                    return {
                        "type": "transitive",
                        "explanation": f"'{subject}'는 '{obj}'의 일종이야. (여러 단계를 거쳐)",
                        "confidence": conf,
                        "depth": depth,
                    }

        return {
            "type": "unknown",
            "explanation": f"'{subject}'가 '{obj}'인지 확실하지 않아.",
            "confidence": 0.0,
        }

    def explain_answer(self, answer):
        if not answer:
            return {"explanation": "모르겠어."}

        t = answer.get("type")
        if t == "qa_answer":
            pairs = answer.get("pairs", [])
            if pairs:
                p = pairs[0]
                return {
                    "explanation": f"이 질문과 비슷한 Q&A를 저장해뒀어. "
                                   f"(신뢰도: {p.get('confidence', 0.5)})",
                    "source": "qa_pairs",
                }

        if t == "answer":
            parts = []
            facts = answer.get("facts", [])
            if facts:
                parts.append(f"직접 저장된 사실 {len(facts)}개를 찾았어.")
            inferences = answer.get("inferences", [])
            if inferences:
                parts.append(f"추론으로 {len(inferences)}개를 알아냈어.")
            transfers = answer.get("transfers", [])
            if transfers:
                parts.append(f"상속으로 {len(transfers)}개를 알아냈어.")
            return {
                "explanation": " ".join(parts) if parts else "관련 정보를 찾았어.",
                "details": {"facts": len(facts), "inferences": len(inferences),
                            "transfers": len(transfers)},
            }

        if t == "causal":
            if "effects" in answer:
                return {"explanation": f"'{answer['cause']}'가 일으키는 것들에 대해 알고 있어."}
            if "causes" in answer:
                return {"explanation": f"'{answer['effect']}'를 일으키는 원인들에 대해 알고 있어."}

        if t == "multi_hop":
            paths = answer.get("paths", [])
            if paths:
                p = paths[0]
                return {
                    "explanation": f"여러 단계를 거쳐 알아냈어: {self._format_path(p)}",
                    "hops": p.get("hops", 0),
                }

        return {"explanation": "설명할 수 없어."}

    def _format_path(self, path):
        parts = []
        for step in path.get("path", []):
            rel, f, t = step["relation"], step["from"], step["to"]
            if rel == "is-a":
                parts.append(f"{f}은 {t}")
            elif rel == "has":
                parts.append(f"{f}은 {t}을 가짐")
            elif rel == "causes":
                parts.append(f"{f}→{t}")
        return " → ".join(parts)