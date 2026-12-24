"""웹 수집 CLI.

일반 페이지(web) 또는 FAQ 페이지(faq) 수집.
robots.txt 오버라이드 옵션 (명시적).
"""
import argparse

from .data_store import DataStore
from .knowledge import KnowledgeStore
from .data_collector import WebCollector
from .faq_collector import FAQCollector
from .question_learner import QuestionLearner


def main():
    p = argparse.ArgumentParser(description="웹 수집 CLI")
    p.add_argument("--urls", nargs="+", required=True, help="수집할 URL 목록")
    p.add_argument("--mode", choices=["web", "faq"], default="web",
                   help="수집 모드 (web: 일반 페이지, faq: FAQ 페이지)")
    p.add_argument("--data-db", default="data.db")
    p.add_argument("--knowledge-db", default="knowledge.db")
    p.add_argument("--question-learner-path", default="question_learner.json")
    p.add_argument("--allow-robots-override", action="store_true",
                   help="robots.txt 무시 (명시적)")
    args = p.parse_args()

    data_store = DataStore(args.data_db)
    respect_robots = not args.allow_robots_override

    if args.allow_robots_override:
        print("[경고] robots.txt 무시 모드 활성화")

    if args.mode == "web":
        collector = WebCollector(data_store, respect_robots=respect_robots)
        for url in args.urls:
            ok = collector.collect(url)
            print(f"[{'OK' if ok else 'FAIL'}] {url}")
    elif args.mode == "faq":
        knowledge_store = KnowledgeStore(args.knowledge_db)
        ql = QuestionLearner()
        ql.load(args.question_learner_path)
        collector = FAQCollector(
            data_store, knowledge_store, ql,
            respect_robots=respect_robots,
        )
        total = 0
        for url in args.urls:
            n = collector.collect(url)
            total += n
            print(f"[{'OK' if n > 0 else 'FAIL'}] {url} ({n} pairs)")
        ql.save(args.question_learner_path)
        print(f"[FAQ] 총 {total}개 Q&A 쌍 수집")
        print(f"[KnowledgeStore] {knowledge_store.stats()}")
        knowledge_store.close()

    print(f"[DataStore] {data_store.stats()}")
    data_store.close()


if __name__ == "__main__":
    main()