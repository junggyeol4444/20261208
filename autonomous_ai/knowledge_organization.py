"""Knowledge organization — 가설 기반 지식 조직화.

기존(통계): 속성 시그니처 그룹핑, 공통 속성 ≥ 2 → similar-to
신규(가설): "개념 C는 카테고리 G에 속한다" 가설 → 예측 → 검증 → 수정

구조적 분류 (통계 아님):
- 같은 부모를 공유하는 개념 그룹
- 같은 속성을 공유하는 개념 그룹
"""
import time
from collections import defaultdict

from .hypothesis import (
    HypothesisStore, LearningLoop, Predictor, Verifier,
    DirectBlameAssigner, Repairer,
)


class CategoryPredictor(Predictor):
    """가설 "개념 C는 카테고리 G에 속한다"를 입력에 적용."""

    def predict(self, hypothesis, input_data):
        concept = input_data.get("concept")
        if not concept:
            return None
        if concept != hypothesis.content.get("concept"):
            return None
        return {
            "concept": concept,
            "category": hypothesis.content.get("category"),
            "applies": True,
        }


class CategoryVerifier(Verifier):
    """예측 검증."""

    def verify(self, prediction, observation):
        obs_type = observation.get("type")
        if obs_type == "structural_check":
            return {
                "correct": bool(observation.get("in_category", False)),
                "evidence": observation.get("evidence"),
            }
        if obs_type == "user_correction":
            return {
                "correct": bool(observation.get("in_category", False)),
                "evidence": {"note": "user correction"},
            }
        return {"correct": True, "evidence": None}


class CategoryRepairer(Repairer):
    """실패한 가설 수정."""

    def repair(self, culprit, failure_context):
        obs = failure_context.get("observation", {})
        obs_type = obs.get("type")
        actions = []

        if obs_type in ("structural_check", "user_correction"):
            if not obs.get("in_category", False):
                actions.append({
                    "action": "retire",
                    "reason": "not in category",
                })

        return actions


class KnowledgeOrganizer:
    """가설 기반 지식 조직화."""

    def __init__(self, knowledge, graph, hypothesis_store=None, **kwargs):
        self.knowledge = knowledge
        self.graph = graph
        self.store = hypothesis_store or HypothesisStore("hypotheses.db")
        self._owns_store = hypothesis_store is None
        self.loop = LearningLoop(
            self.store,
            CategoryPredictor(),
            CategoryVerifier(),
            DirectBlameAssigner(),
            CategoryRepairer(),
        )
        self.organization_log = []
        self.categories = {}
        self.discovered_relations = []

    # ============================================================
    # 1. 자동 분류 (구조적)
    # ============================================================

    def auto_categorize(self, min_group_size=2):
        """개념을 구조적으로 자동 분류.

        통계적 속성 시그니처 아님.
        구조적: 같은 부모를 공유하는 개념 그룹.
        """
        rows = self.knowledge.conn.execute(
            "SELECT DISTINCT subject FROM facts"
        ).fetchall()

        # 부모별 자식 그룹
        parent_children = defaultdict(list)
        for r in rows:
            subject = r["subject"]
            parents = self.graph.get_parents(subject)
            for parent, _ in parents:
                parent_children[parent].append(subject)

        categorized = 0
        new_categories = []
        for parent, children in parent_children.items():
            unique_children = list(dict.fromkeys(children))
            if len(unique_children) < min_group_size:
                continue

            category_name = f"under_{parent}"
            if category_name not in self.categories:
                self.categories[category_name] = []
                new_categories.append({
                    "category": category_name,
                    "parent": parent,
                    "concepts": unique_children,
                    "size": len(unique_children),
                })

            for c in unique_children:
                if c not in self.categories[category_name]:
                    self.categories[category_name].append(c)
                    categorized += 1

                # 가설 등록/검증
                hyps = self.store.find_matching(
                    kind="category",
                    predicate=lambda x, cn=c, cat=category_name: (
                        x.get("concept") == cn and x.get("category") == cat
                    ),
                    status=None,
                )
                if not hyps:
                    hyp = self.store.add_hypothesis(
                        kind="category",
                        content={
                            "concept": c,
                            "category": category_name,
                            "parent": parent,
                        },
                        created_from={
                            "source": "shared_parent",
                            "parent": parent,
                        },
                    )
                    hyps = [hyp]
                records = self.loop.predict(hyps, {"concept": c})
                self.loop.observe(
                    records,
                    {
                        "type": "structural_check",
                        "in_category": True,
                        "evidence": {"shared_parent": parent},
                    },
                    source="self_consistency",
                )

                # 그래프에 카테고리 관계 추가
                existing = self.knowledge.query_relations(
                    concept_a=c, relation="is-a", concept_b=category_name
                )
                if not existing:
                    self.graph.add_relation(
                        c, "is-a", category_name,
                        confidence=0.6, source="auto_categorize",
                    )

        result = {
            "categorized": categorized,
            "new_categories": new_categories,
            "total_categories": len(self.categories),
            "timestamp": int(time.time()),
        }
        self.organization_log.append(result)
        return result

    # ============================================================
    # 2. 분류체계 구축 (구조적, 유지)
    # ============================================================

    def build_taxonomy(self, root_concept=None, max_depth=4):
        if root_concept is None:
            rows = self.knowledge.conn.execute("""
                SELECT concept_b, COUNT(*) as c FROM relations
                WHERE relation = 'is-a'
                GROUP BY concept_b ORDER BY c DESC LIMIT 1
            """).fetchone()
            if not rows:
                return {"error": "is-a 관계 없음"}
            root_concept = rows["concept_b"]

        taxonomy = self._build_tree(
            root_concept, max_depth=max_depth, visited=set()
        )
        return {
            "root": root_concept,
            "taxonomy": taxonomy,
            "timestamp": int(time.time()),
        }

    def _build_tree(self, concept, max_depth, visited, current_depth=0):
        if current_depth >= max_depth or concept in visited:
            return {"concept": concept, "children": []}

        visited.add(concept)
        children = []
        for child, conf in self.graph.get_children(concept):
            if child in visited:
                continue
            subtree = self._build_tree(
                child, max_depth, visited, current_depth + 1
            )
            subtree["confidence"] = round(conf, 3)
            children.append(subtree)

        return {"concept": concept, "children": children}

    # ============================================================
    # 3. 관계 발견 (구조적)
    # ============================================================

    def discover_relations(self, min_common_properties=2):
        """암묵적 관계 발견.

        통계적 공통 속성 수 아님.
        구조적: 같은 부모를 공유하는 개념 → similar-to.
        """
        rows = self.knowledge.conn.execute(
            "SELECT DISTINCT subject FROM facts"
        ).fetchall()

        # 부모별 자식 그룹
        parent_children = defaultdict(list)
        for r in rows:
            subject = r["subject"]
            parents = self.graph.get_parents(subject)
            for parent, _ in parents:
                parent_children[parent].append(subject)

        discovered = []
        for parent, children in parent_children.items():
            unique_children = list(dict.fromkeys(children))
            if len(unique_children) < 2:
                continue

            for i in range(len(unique_children)):
                for j in range(i + 1, len(unique_children)):
                    a, b = unique_children[i], unique_children[j]
                    existing = self.knowledge.query_relations(
                        concept_a=a, relation="similar-to", concept_b=b
                    )
                    if existing:
                        continue

                    self.graph.add_relation(
                        a, "similar-to", b,
                        confidence=0.6, source="discovery",
                    )
                    discovered.append({
                        "a": a, "b": b,
                        "shared_parent": parent,
                    })

        result = {
            "discovered": len(discovered),
            "relations": discovered[:10],
            "timestamp": int(time.time()),
        }
        self.discovered_relations.extend(discovered)
        return result

    # ============================================================
    # 4. 개념 연결 (구조적, 유지)
    # ============================================================

    def link_related_concepts(self, concept, max_links=5):
        parents = {p for p, _ in self.graph.get_parents(concept)}
        if not parents:
            return {"linked": 0}

        siblings = defaultdict(int)
        for parent in parents:
            for child, _ in self.graph.get_children(parent):
                if child != concept:
                    siblings[child] += 1

        top_siblings = sorted(
            siblings.items(), key=lambda x: -x[1]
        )[:max_links]

        linked = 0
        for sib, common_parents in top_siblings:
            existing = self.knowledge.query_relations(
                concept_a=concept, relation="related-to", concept_b=sib
            )
            if existing:
                continue

            confidence = min(0.7, 0.3 + common_parents * 0.1)
            self.graph.add_relation(
                concept, "related-to", sib,
                confidence=confidence, source="concept_linking",
            )
            linked += 1

        return {
            "concept": concept,
            "linked": linked,
            "siblings": [
                {"concept": s, "common_parents": n}
                for s, n in top_siblings
            ],
        }

    # ============================================================
    # 5. 온톨로지 강화 (구조적, 유지)
    # ============================================================

    def enrich_ontology(self):
        rows = self.knowledge.conn.execute(
            "SELECT name, kind, description FROM concepts"
        ).fetchall()

        enriched = 0
        for r in rows:
            name = r["name"]
            kind = r["kind"]
            desc = r["description"]

            if not kind or kind == "entity":
                inferred_kind = self._infer_kind(name)
                if inferred_kind != kind:
                    self.knowledge.conn.execute(
                        "UPDATE concepts SET kind = ? WHERE name = ?",
                        (inferred_kind, name),
                    )
                    enriched += 1

            if not desc:
                facts = self.knowledge.query_facts(subject=name)
                if facts:
                    summary = f"{name}: " + ", ".join(
                        f"{f['predicate']} {f['object']}"
                        for f in facts[:3]
                    )
                    self.knowledge.conn.execute(
                        "UPDATE concepts SET description = ? WHERE name = ?",
                        (summary, name),
                    )
                    enriched += 1

        self.knowledge.conn.commit()
        return {
            "enriched": enriched,
            "total_concepts": len(rows),
            "timestamp": int(time.time()),
        }

    def _infer_kind(self, concept_name):
        parents = self.graph.get_parents(concept_name)
        for parent, _ in parents[:3]:
            pc = self.knowledge.get_concept(parent)
            if pc and pc.get("kind") and pc["kind"] != "entity":
                return pc["kind"]

        descendants = self.graph.get_descendants(concept_name)
        if len(descendants) >= 5:
            return "category"
        if len(descendants) >= 2:
            return "class"

        facts = self.knowledge.query_facts(subject=concept_name)
        if len(facts) >= 5:
            return "entity"

        return "entity"

    # ============================================================
    # 6. 그래프 정리 (구조적, 유지)
    # ============================================================

    def cleanup_graph(self):
        rows = self.knowledge.conn.execute("""
            SELECT concept_a, relation, concept_b, COUNT(*) as c
            FROM relations
            GROUP BY concept_a, relation, concept_b
            HAVING c > 1
        """).fetchall()

        merged = 0
        for r in rows:
            relations = self.knowledge.conn.execute(
                """SELECT id, confidence FROM relations
                   WHERE concept_a = ? AND relation = ? AND concept_b = ?
                   ORDER BY confidence DESC""",
                (r["concept_a"], r["relation"], r["concept_b"]),
            ).fetchall()

            if len(relations) > 1:
                for rel in relations[1:]:
                    self.knowledge.conn.execute(
                        "DELETE FROM relations WHERE id = ?", (rel["id"],)
                    )
                    merged += 1

        self.knowledge.conn.commit()

        rows = self.knowledge.conn.execute(
            "SELECT id, concept_a, relation, concept_b, confidence "
            "FROM relations WHERE confidence < 0.4"
        ).fetchall()

        reinforced = 0
        for r in rows:
            if r["relation"] == "is-a":
                facts = self.knowledge.query_facts(
                    subject=r["concept_a"],
                    predicate="is",
                    obj=r["concept_b"],
                )
                if facts:
                    new_conf = min(0.8, r["confidence"] + 0.2)
                    self.knowledge.conn.execute(
                        "UPDATE relations SET confidence = ? WHERE id = ?",
                        (new_conf, r["id"]),
                    )
                    reinforced += 1

        self.knowledge.conn.commit()

        return {
            "merged_duplicates": merged,
            "reinforced": reinforced,
            "timestamp": int(time.time()),
        }

    # ============================================================
    # 7. 전체 조직화 사이클
    # ============================================================

    def organize_all(self):
        results = {}

        try:
            results["categorize"] = self.auto_categorize()
        except Exception as e:
            results["categorize"] = {"error": str(e)}

        try:
            results["discover_relations"] = self.discover_relations()
        except Exception as e:
            results["discover_relations"] = {"error": str(e)}

        try:
            results["enrich_ontology"] = self.enrich_ontology()
        except Exception as e:
            results["enrich_ontology"] = {"error": str(e)}

        try:
            results["cleanup_graph"] = self.cleanup_graph()
        except Exception as e:
            results["cleanup_graph"] = {"error": str(e)}

        linked_total = 0
        try:
            rows = self.knowledge.conn.execute(
                "SELECT DISTINCT subject FROM facts LIMIT 20"
            ).fetchall()
            for r in rows:
                l = self.link_related_concepts(r["subject"])
                linked_total += l.get("linked", 0)
        except Exception:
            pass

        summary = {
            "timestamp": int(time.time()),
            "categorized": results.get("categorize", {}).get("categorized", 0),
            "relations_discovered": results.get(
                "discover_relations", {}
            ).get("discovered", 0),
            "ontology_enriched": results.get(
                "enrich_ontology", {}
            ).get("enriched", 0),
            "duplicates_merged": results.get(
                "cleanup_graph", {}
            ).get("merged_duplicates", 0),
            "concepts_linked": linked_total,
            "details": results,
        }
        self.organization_log.append(summary)
        return summary

    # ============================================================
    # 8. 사용자 정정
    # ============================================================

    def correct(self, concept, category, in_category):
        """사용자 정정: 이 개념은 이 카테고리에 속한다/아니다."""
        hyps = self.store.find_matching(
            kind="category",
            predicate=lambda x, cn=concept, cat=category: (
                x.get("concept") == cn and x.get("category") == cat
            ),
            status="active",
        )
        if not hyps:
            return {"corrected": False}
        records = self.loop.predict(hyps, {"concept": concept})
        self.loop.observe(
            records,
            {"type": "user_correction", "in_category": in_category},
            source="user_correction",
        )
        return {"corrected": True}

    # ============================================================
    # 9. 조회
    # ============================================================

    def get_categories(self):
        return [
            {"category": name, "concepts": concepts, "size": len(concepts)}
            for name, concepts in self.categories.items()
        ]

    def get_concept_category(self, concept):
        for name, concepts in self.categories.items():
            if concept in concepts:
                return name
        return None

    def stats(self):
        hyps = self.store.find_hypotheses(kind="category")
        return {
            "total_categories": len(self.categories),
            "total_discovered_relations": len(self.discovered_relations),
            "organization_cycles": len(self.organization_log),
            "total_hypotheses": len(hyps),
            "active": sum(1 for h in hyps if h.status == "active"),
            "recent": self.organization_log[-1] if self.organization_log else None,
        }

    def close(self):
        if self._owns_store:
            self.store.close()