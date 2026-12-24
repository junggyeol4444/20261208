"""Concept graph for transfer learning (만류귀종)."""
import heapq


class KnowledgeGraph:
    """Concept graph with inheritance and transfer."""

    def __init__(self, store):
        self.store = store

    def add_concept(self, name, kind="entity", description=None):
        self.store.add_concept(name, kind, description)

    def add_relation(self, a, relation, b, confidence=0.5, source=None):
        self.store.add_relation(a, relation, b, confidence, source)

    def get_parents(self, concept):
        rows = self.store.query_relations(concept_a=concept, relation="is-a")
        return [(r["concept_b"], r["confidence"]) for r in rows]

    def get_children(self, concept):
        rows = self.store.query_relations(concept_b=concept, relation="is-a")
        return [(r["concept_a"], r["confidence"]) for r in rows]

    def get_ancestors(self, concept, max_depth=5):
        """최대 신뢰도 경로로 조상 탐색 (Dijkstra 변형)."""
        visited = {concept: 1.0}
        result = []
        heap = [(-1.0, concept, 0, 1.0)]

        while heap:
            neg_conf, current, depth, conf = heapq.heappop(heap)
            if depth >= max_depth:
                continue
            for parent, edge_conf in self.get_parents(current):
                combined = conf * edge_conf
                if parent not in visited or combined > visited[parent]:
                    visited[parent] = combined
                    result.append((parent, combined, depth + 1))
                    heapq.heappush(heap, (-combined, parent, depth + 1, combined))

        return result

    def get_descendants(self, concept, max_depth=5):
        """최대 신뢰도 경로로 자손 탐색."""
        visited = {concept: 1.0}
        result = []
        heap = [(-1.0, concept, 0, 1.0)]

        while heap:
            neg_conf, current, depth, conf = heapq.heappop(heap)
            if depth >= max_depth:
                continue
            for child, edge_conf in self.get_children(current):
                combined = conf * edge_conf
                if child not in visited or combined > visited[child]:
                    visited[child] = combined
                    result.append((child, combined, depth + 1))
                    heapq.heappush(heap, (-combined, child, depth + 1, combined))

        return result

    def inherits_property(self, concept, property_name):
        direct = self.store.query_relations(
            concept_a=concept, relation="has", concept_b=property_name
        )
        if direct:
            return True, concept, direct[0]["confidence"]

        for ancestor, conf, depth in self.get_ancestors(concept):
            ancestor_has = self.store.query_relations(
                concept_a=ancestor, relation="has", concept_b=property_name
            )
            if ancestor_has:
                return True, ancestor, conf * ancestor_has[0]["confidence"]

        return False, None, 0.0

    def transfer(self, source_domain, target_domain):
        source_concepts = {c for c, _ in self.get_descendants(source_domain)}
        target_concepts = {c for c, _ in self.get_descendants(target_domain)}
        return list(source_concepts & target_concepts)