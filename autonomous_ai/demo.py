"""지식 시스템 데모.

하드코딩된 주제 없음. --topic, --lang 필수.
"""
import argparse

from .knowledge import KnowledgeStore
from .knowledge_graph import KnowledgeGraph
from .morphology import MorphologyLearner
from .syntax import SyntaxLearner
from .extractor import FactExtractor
from .inference import InferenceEngine
from .data_store import DataStore
from .data_collector import WikipediaCollector
from .parser import extract_sentences


def main():
    p = argparse.ArgumentParser(description="지식 시스템 데모")
    p.add_argument("--topic", required=True, help="수집 주제")
    p.add_argument("--lang", required=True, help="Wikipedia 언어 코드 (ko, en 등)")
    p.add_argument("--collect-limit", type=int, default=5)
    p.add_argument("--data-db", default="data.db")
    p.add_argument("--knowledge-db", default="knowledge.db")
    args = p.parse_args()

    data_store = DataStore(args.data_db)
    if data_store.count() == 0:
        print(f"[Collector] Wikipedia 수집: '{args.topic}' (lang={args.lang})")
        collector = WikipediaCollector(data_store, lang=args.lang)
        n = collector.collect(args.topic, limit=args.collect_limit)
        print(f"[Collector] {n}개 문서 수집")

    docs = data_store.get_documents(limit=100)
    if not docs:
        print("[Error] 문서 없음. 인터넷 연결 확인.")
        return

    sentences = []
    for doc in docs:
        sents = extract_sentences(doc["content"], max_sentences=20)
        sentences.extend(sents)

    print(f"[Data] {len(sentences)}개 문장 / {len(docs)}개 문서")

    morphology = MorphologyLearner(min_diversity=3, min_freq=2)
    morphology.observe(sentences)
    morphology.learn()
    print(f"[Morphology] 학습된 조사: {morphology.learned_particles[:10]}")

    syntax = SyntaxLearner(morphology, min_pattern_freq=2)
    syntax.observe(sentences)
    syntax.learn()
    print(f"[Syntax] 학습된 패턴: {syntax.learned_patterns[:5]}")

    store = KnowledgeStore(args.knowledge_db)
    graph = KnowledgeGraph(store)
    extractor = FactExtractor(morphology, syntax)

    n_facts = 0
    for sent in sentences[:200]:
        facts = extractor.extract(sent)
        for subject, predicate, obj, conf in facts:
            store.add_fact(subject, predicate, obj, source="wikipedia", confidence=conf)
            if predicate == "is":
                graph.add_relation(subject, "is-a", obj, confidence=conf, source="wikipedia")
            n_facts += 1

    print(f"[Extractor] {n_facts}개 사실 추출")
    print(f"[KnowledgeStore] {store.stats()}")

    print("\n[Query] 샘플 사실:")
    for f in store.query_facts()[:10]:
        print(f"  ({f['subject']}, {f['predicate']}, {f['object']})")

    data_store.close()
    store.close()


if __name__ == "__main__":
    main()