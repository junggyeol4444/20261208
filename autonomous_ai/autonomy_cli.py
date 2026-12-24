"""CLI for autonomous learning loop."""
import argparse
import time

from .knowledge import KnowledgeStore
from .knowledge_graph import KnowledgeGraph
from .morphology import MorphologyLearner
from .syntax import SyntaxLearner
from .extractor import FactExtractor
from .data_store import DataStore
from .autonomy import AutonomyLoop


def main():
    p = argparse.ArgumentParser(description="Autonomous learning loop")
    p.add_argument("--cycles", type=int, default=5)
    p.add_argument("--interval", type=int, default=10)
    p.add_argument("--knowledge-db", default="knowledge.db")
    p.add_argument("--data-db", default="data.db")
    p.add_argument("--topic", default=None)
    p.add_argument(
        "--lang", required=True,
        help="Wikipedia 언어 코드 (ko, en 등)",
    )
    args = p.parse_args()

    knowledge = KnowledgeStore(args.knowledge_db)
    data_store = DataStore(args.data_db)
    morphology = MorphologyLearner()
    syntax = SyntaxLearner(morphology)
    extractor = FactExtractor(morphology, syntax)

    loop = AutonomyLoop(
        knowledge, data_store, morphology, syntax, extractor,
        lang=args.lang,
    )

    try:
        for i in range(args.cycles):
            result = loop.run_cycle(topic=args.topic)
            print(f"[Cycle {result['cycle']}] topic={result['topic']}")
            print(f"  collected: {result['collected']}")
            print(f"  sentences: {result['sentences']}")
            print(f"  facts: {result['facts_extracted']}")
            print(f"  stats: {result['stats']}")
            if i < args.cycles - 1:
                time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\n[Stopped]")

    knowledge.close()
    data_store.close()


if __name__ == "__main__":
    main()