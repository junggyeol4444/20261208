"""Inference engine.

- Deduction: transitive reasoning
- Contradiction detection
- Confidence propagation
"""


class InferenceEngine:
    """Reasoning over the knowledge store."""

    def __init__(self, store, graph):
        self.store = store
        self.graph = graph

    def deduce(self, subject, predicate):
        """Deduce facts about `subject` with `predicate`.

        Returns list of (object, confidence, reason) tuples.
        """
        results = []

        direct = self.store.query_facts(subject=subject, predicate=predicate)
        for f in direct:
            results.append((f["object"], f["confidence"], "direct"))

        if predicate in ("has", "is"):
            for ancestor, conf, depth in self.graph.get_ancestors(subject):
                ancestor_facts = self.store.query_facts(
                    subject=ancestor, predicate=predicate
                )
                for f in ancestor_facts:
                    results.append((
                        f["object"],
                        conf * f["confidence"],
                        f"inherited from {ancestor} (depth {depth})",
                    ))

        return results

    def is_a(self, subject, obj):
        """Is `subject` a `obj`? (direct or transitive)"""
        direct = self.store.query_facts(
            subject=subject, predicate="is", obj=obj
        )
        if direct:
            return True, direct[0]["confidence"], "direct"

        for ancestor, conf, depth in self.graph.get_ancestors(subject):
            if ancestor == obj:
                return True, conf, f"transitive (depth {depth})"

        return False, 0.0, None

    def find_contradictions(self):
        """Find all contradictions in the knowledge store."""
        return self.store.find_contradictions()

    def explain(self, subject, predicate, obj):
        """Explain why (subject, predicate, obj) is true or false."""
        direct = self.store.query_facts(
            subject=subject, predicate=predicate, obj=obj
        )
        if direct:
            f = direct[0]
            return {
                "answer": True,
                "confidence": f["confidence"],
                "reason": f"direct fact (source: {f['source']})",
            }

        if predicate in ("has", "is"):
            for ancestor, conf, depth in self.graph.get_ancestors(subject):
                anc_facts = self.store.query_facts(
                    subject=ancestor, predicate=predicate, obj=obj
                )
                if anc_facts:
                    return {
                        "answer": True,
                        "confidence": conf * anc_facts[0]["confidence"],
                        "reason": f"{subject} is-a {ancestor}, and {ancestor} {predicate} {obj}",
                    }

        return {
            "answer": False,
            "confidence": 0.0,
            "reason": "no supporting evidence",
        }