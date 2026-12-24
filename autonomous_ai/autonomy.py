"""자율 학습 루프.

하드코딩된 주제 없음. 지식 공백에서 학습.
언어는 필수 인자.
사실 저장 시 belief_revision을 거쳐 모순 자동 해결.
8단계: fact_cross_verifier가 있으면 사실 저장 후 교차 검증.
"""
from .data_collector import WikipediaCollector
from .parser import extract_sentences


class AutonomyLoop:
    """자율 학습 루프."""

    def __init__(self, knowledge, data_store, morphology, syntax,
                 extractor, lang, belief_revision=None,
                 fact_cross_verifier=None):
        self.knowledge = knowledge
        self.data_store = data_store
        self.morphology = morphology
        self.syntax = syntax
        self.extractor = extractor
        self.lang = lang
        self.belief_revision = belief_revision
        self.fact_cross_verifier = fact_cross_verifier
        self.cycle_count = 0
        self.history = []

    def find_knowledge_gaps(self, limit=5):
        gaps = []
        rows = self.knowledge.conn.execute(
            """SELECT subject, COUNT(*) as c FROM facts
               GROUP BY subject ORDER BY c ASC LIMIT ?""",
            (limit,),
        ).fetchall()
        for r in rows:
            gaps.append(r["subject"])
        return gaps[:limit]

    def find_unknown_concepts(self, limit=5):
        rows = self.knowledge.conn.execute(
            """SELECT DISTINCT object FROM facts
               WHERE object NOT IN (SELECT DISTINCT subject FROM facts)
               LIMIT ?""",
            (limit,),
        ).fetchall()
        return [r["object"] for r in rows]

    def _add_fact(self, subject, predicate, obj, source, confidence):
        """belief_revision이 있으면用它, 없으면 직접."""
        if self.belief_revision:
            return self.belief_revision.revise(
                subject, predicate, obj,
                source=source, confidence=confidence,
            )
        self.knowledge.add_fact(
            subject, predicate, obj,
            source=source, confidence=confidence,
        )
        return {"action": "added"}

    def run_cycle(self, topic=None):
        self.cycle_count += 1
        if topic is None:
            gaps = self.find_knowledge_gaps()
            if gaps:
                topic = gaps[0]
            else:
                unknowns = self.find_unknown_concepts()
                if unknowns:
                    topic = unknowns[0]

        collector = WikipediaCollector(
            self.data_store, lang=self.lang
        )
        if topic:
            n_collected = collector.collect(topic, limit=3)
        else:
            n_collected = collector.collect_random(limit=3)

        docs = self.data_store.get_documents(limit=200)
        sentences = []
        for doc in docs:
            sents = extract_sentences(
                doc["content"], max_sentences=10
            )
            sentences.extend(sents)

        if sentences:
            self.morphology.observe(sentences)
            self.morphology.learn()
            self.syntax.observe(sentences)
            self.syntax.learn()

        n_facts = 0
        n_revised = 0
        for sent in sentences[:200]:
            facts = self.extractor.extract(sent)
            for subject, predicate, obj, conf in facts:
                result = self._add_fact(
                    subject, predicate, obj,
                    source="autonomy", confidence=conf,
                )
                if isinstance(result, dict) and result.get("action") == "revised":
                    n_revised += 1
                n_facts += 1

        # 8단계: 사실 교차 검증
        n_verified = 0
        if self.fact_cross_verifier is not None:
            try:
                verify_result = self.fact_cross_verifier.verify_low_confidence_facts(
                    limit=5
                )
                n_verified = verify_result.get("verified_count", 0)
            except Exception:
                pass

        result = {
            "cycle": self.cycle_count,
            "topic": topic or "(random)",
            "collected": n_collected,
            "sentences": len(sentences),
            "facts_extracted": n_facts,
            "facts_revised": n_revised,
            "facts_verified": n_verified,
            "stats": self.knowledge.stats(),
        }
        self.history.append(result)
        return result