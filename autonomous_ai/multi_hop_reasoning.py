"""Multi-hop reasoning — 여러 단계 추론."""
from collections import deque


class MultiHopReasoner:
    """여러 단계를 거치는 추론."""

    def __init__(self, knowledge, graph, causal=None):
        self.knowledge = knowledge
        self.graph = graph
        self.causal = causal

    def reason(self, start, goal, max_hops=5):
        paths = []
        paths.extend(self._reason_is_a(start, goal, max_hops))
        paths.extend(self._reason_has(start, goal, max_hops))
        if self.causal:
            paths.extend(self._reason_causal(start, goal, max_hops))
        paths.extend(self._reason_mixed(start, goal, max_hops))
        paths.sort(key=lambda p: -p["confidence"])
        return paths[:5]

    def _reason_is_a(self, start, goal, max_hops):
        paths = []
        visited = {start}
        queue = deque([(start, [], 1.0)])
        while queue:
            current, path, conf = queue.popleft()
            if len(path) >= max_hops:
                continue
            for parent, edge_conf in self.graph.get_parents(current):
                if parent in visited:
                    continue
                visited.add(parent)
                new_path = path + [{"relation": "is-a", "from": current,
                                    "to": parent, "confidence": edge_conf}]
                new_conf = conf * edge_conf
                if parent == goal:
                    paths.append({"type": "is-a-chain", "path": new_path,
                                  "confidence": new_conf, "hops": len(new_path)})
                else:
                    queue.append((parent, new_path, new_conf))
        return paths

    def _reason_has(self, start, goal, max_hops):
        paths = []
        for ancestor, anc_conf, depth in self.graph.get_ancestors(start, max_depth=max_hops):
            has_facts = self.knowledge.query_relations(
                concept_a=ancestor, relation="has", concept_b=goal
            )
            for hf in has_facts:
                paths.append({
                    "type": "has-inheritance",
                    "path": [
                        {"relation": "is-a", "from": start, "to": ancestor, "confidence": anc_conf},
                        {"relation": "has", "from": ancestor, "to": goal, "confidence": hf["confidence"]},
                    ],
                    "confidence": anc_conf * hf["confidence"],
                    "hops": depth + 1,
                })
        return paths

    def _reason_causal(self, start, goal, max_hops):
        if not self.causal:
            return []
        paths = []
        visited = {start}
        queue = deque([(start, [], 1.0)])
        while queue:
            current, path, conf = queue.popleft()
            if len(path) >= max_hops:
                continue
            for edge in self.causal.get_effects(current):
                effect = edge["effect"]
                if effect in visited:
                    continue
                visited.add(effect)
                new_path = path + [{"relation": "causes", "from": current,
                                    "to": effect, "confidence": edge["strength"]}]
                new_conf = conf * edge["strength"]
                if effect == goal:
                    paths.append({"type": "causal-chain", "path": new_path,
                                  "confidence": new_conf, "hops": len(new_path)})
                else:
                    queue.append((effect, new_path, new_conf))
        return paths

    def _reason_mixed(self, start, goal, max_hops):
        paths = []
        for ancestor, anc_conf, depth in self.graph.get_ancestors(start, max_depth=max_hops):
            for hf in self.knowledge.query_relations(concept_a=ancestor, relation="has"):
                mid = hf["concept_b"]
                for mid_anc, mid_conf, mid_depth in self.graph.get_ancestors(mid, max_depth=2):
                    if mid_anc == goal:
                        paths.append({
                            "type": "mixed-chain",
                            "path": [
                                {"relation": "is-a", "from": start, "to": ancestor, "confidence": anc_conf},
                                {"relation": "has", "from": ancestor, "to": mid, "confidence": hf["confidence"]},
                                {"relation": "is-a", "from": mid, "to": goal, "confidence": mid_conf},
                            ],
                            "confidence": anc_conf * hf["confidence"] * mid_conf,
                            "hops": depth + 1 + mid_depth,
                        })
        return paths

    def explain_path(self, path):
        if not path:
            return ""
        parts = []
        for step in path["path"]:
            rel, f, t = step["relation"], step["from"], step["to"]
            if rel == "is-a":
                parts.append(f"{f}은 {t}이다")
            elif rel == "has":
                parts.append(f"{f}은 {t}을 가지고 있다")
            elif rel == "causes":
                parts.append(f"{f}은 {t}을 일으킨다")
        return " → ".join(parts)