"""Knowledge compression — 가설 기반 압축.

기존(통계): min_support, 공통 속성 그룹핑
신규(가설): "개념 C는 이 속성 그룹에 속한다" 가설 → 예측 → 검증 → 수정

구조적 압축 (통계 아님):
- 원본 facts 유지
- 요약은 구조적 관계(그래프 부모·자식·인과)로만 생성
- 클러스터는 "같은 부모를 공유하는가"로만
"""
import json
import time
from collections import defaultdict

from .hypothesis import (
    HypothesisStore, LearningLoop, Predictor, Verifier,
    DirectBlameAssigner, Repairer,
)


class CompressionPredictor(Predictor):
    """가설 "개념 C는 이 그룹에 속한다"를 입력에 적용."""

    def predict(self, hypothesis, input_data):
        concept = input_data.get("concept")
        if not concept:
            return None
        if concept != hypothesis.content.get("concept"):
            return None
        return {
            "concept": concept,
            "group": hypothesis.content.get("group"),
            "applies": True,
        }


class CompressionVerifier(Verifier):
    """예측 검증."""

    def verify(self, prediction, observation):
        obs_type = observation.get("type")
        if obs_type == "structural_check":
            return {
                "correct": bool(observation.get("in_group", False)),
                "evidence": observation.get("evidence"),
            }
        if obs_type == "user_correction":
            return {
                "correct": bool(observation.get("in_group", False)),
                "evidence": {"note": "user correction"},
            }
        return {"correct": True, "evidence": None}


class CompressionRepairer(Repairer):
    """실패한 가설 수정."""

    def repair(self, culprit, failure_context):
        obs = failure_context.get("observation", {})
        obs_type = obs.get("type")
        actions = []

        if obs_type in ("structural_check", "user_correction"):
            if not obs.get("in_group", False):
                actions.append({
                    "action": "retire",
                    "reason": "not in group",
                })

        return actions


class KnowledgeCompressor:
    """가설 기반 지식 압축기."""

    def __init__(self, knowledge, graph, hypothesis_store=None, **kwargs):
        self.knowledge = knowledge
        self.graph = graph
        self.store = hypothesis_store or HypothesisStore("hypotheses.db")
        self._owns_store = hypothesis_store is None
        self.loop = LearningLoop(
            self.store,
            CompressionPredictor(),
            CompressionVerifier(),
            DirectBlameAssigner(),
            CompressionRepairer(),
        )
        self.compression_log = []
        self.summaries = {}

    def compress_facts(self, subject):
        """한 주체의 사실을 구조적 요약으로."""
        facts = self.knowledge.query_facts(subject=subject)
        if not facts:
            return None

        by_predicate = defaultdict(list)
        for f in facts:
            by_predicate[f["predicate"]].append(f["object"])

        # 구조적 요약: 그래프 관계 추가
        parents = [p for p, _ in self.graph.get_parents(subject)]
        children = [c for c, _ in self.graph.get_children(subject)]

        summary = {
            "subject": subject,
            "fact_count": len(facts),
            "by_predicate": dict(by_predicate),
            "parents": parents[:5],
            "children": children[:5],
            "compressed_at": int(time.time()),
        }

        concept = self.knowledge.get_concept(subject)
        if concept:
            self.knowledge.conn.execute(
                "UPDATE concepts SET description = ? WHERE name = ?",
                (json.dumps(summary, ensure_ascii=False), subject),
            )
            self.knowledge.conn.commit()

        self.summaries[subject] = summary
        return summary

    def compress_all(self, min_facts=2):
        """모든 개념 압축.

        min_facts 인자는 호환성용. 통계로는 쓰지 않음.
        facts가 하나라도 있는 개념은 압축.
        """
        rows = self.knowledge.conn.execute(
            "SELECT DISTINCT subject FROM facts"
        ).fetchall()

        compressed = 0
        for r in rows:
            if self.compress_facts(r["subject"]):
                compressed += 1

        result = {
            "compressed_concepts": compressed,
            "timestamp": int(time.time()),
        }
        self.compression_log.append(result)
        return result

    def build_hierarchy(self, concept):
        """계층 구조 구축: 상위 개념으로 요약."""
        ancestors = self.graph.get_ancestors(concept)
        if not ancestors:
            return None

        hierarchy = []
        for anc, conf, depth in ancestors[:3]:
            descendants = self.graph.get_descendants(anc)
            desc_facts = []
            for d, _ in descendants[:10]:
                facts = self.knowledge.query_facts(subject=d)
                desc_facts.extend(facts[:2])

            hierarchy.append({
                "ancestor": anc,
                "confidence": round(conf, 3),
                "depth": depth,
                "descendant_count": len(descendants),
                "sample_facts": [
                    {"subject": f["subject"], "object": f["object"]}
                    for f in desc_facts[:5]
                ],
            })

        return {
            "concept": concept,
            "hierarchy": hierarchy,
        }

    def extract_patterns(self, min_support=3):
        """패턴 추출 (구조적).

        min_support 인자는 호환성용. 통계로는 쓰지 않음.
        구조적: predicate별로 등장하는 개념들의 그래프 관계.
        """
        rows = self.knowledge.conn.execute(
            "SELECT DISTINCT predicate FROM facts"
        ).fetchall()

        patterns = []
        for r in rows:
            predicate = r["predicate"]
            subjects = self.knowledge.conn.execute(
                "SELECT DISTINCT subject FROM facts WHERE predicate = ?",
                (predicate,),
            ).fetchall()
            objects = self.knowledge.conn.execute(
                "SELECT DISTINCT object FROM facts WHERE predicate = ?",
                (predicate,),
            ).fetchall()

            patterns.append({
                "predicate": predicate,
                "subject_count": len(subjects),
                "object_count": len(objects),
                "sample_subjects": [s["subject"] for s in subjects[:5]],
                "sample_objects": [o["object"] for o in objects[:5]],
            })

        return {
            "patterns": patterns,
            "pattern_count": len(patterns),
        }

    def build_index(self):
        self.compress_all()
        return {
            "indexed_concepts": len(self.summaries),
            "timestamp": int(time.time()),
        }

    def query_compressed(self, subject):
        summary = self.summaries.get(subject)
        if not summary:
            summary = self.compress_facts(subject)

        facts = self.knowledge.query_facts(subject=subject)
        return {
            "summary": summary,
            "raw_facts": [
                {
                    "predicate": f["predicate"],
                    "object": f["object"],
                    "confidence": f.get("confidence", 0.5),
                }
                for f in facts
            ],
            "total_facts": len(facts),
        }

    def cluster_concepts(self, min_common=2):
        """개념 클러스터링 (구조적).

        통계적 공통 속성 수 아님.
        구조적: 같은 부모를 공유하는 개념들.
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

        result = []
        for parent, children in parent_children.items():
            unique_children = list(dict.fromkeys(children))
            if len(unique_children) < min_common:
                continue
            result.append({
                "shared_parent": parent,
                "concepts": unique_children,
                "size": len(unique_children),
            })

        result.sort(key=lambda x: -x["size"])
        return result[:10]

    def correct(self, concept, group, in_group):
        """사용자 정정."""
        hyps = self.store.find_matching(
            kind="compression_group",
            predicate=lambda c, cn=concept, g=group: (
                c.get("concept") == cn and c.get("group") == g
            ),
            status="active",
        )
        if not hyps:
            return {"corrected": False}
        records = self.loop.predict(hyps, {"concept": concept})
        self.loop.observe(
            records,
            {"type": "user_correction", "in_group": in_group},
            source="user_correction",
        )
        return {"corrected": True}

    def stats(self):
        return {
            "compressed_concepts": len(self.summaries),
            "compression_cycles": len(self.compression_log),
            "recent": self.compression_log[-1] if self.compression_log else None,
        }

    def close(self):
        if self._owns_store:
            self.store.close()