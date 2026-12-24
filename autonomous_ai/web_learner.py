"""Web learner — 웹에서 자동 학습."""
import time

from .web_search import web_search, fetch_wikipedia_summary
from .data_collector import WikipediaCollector
from .parser import extract_sentences


class WebLearner:
    """웹 학습: 검색 → 수집 → 지식 추출."""

    def __init__(self, knowledge, data_store, reading_engine,
                 morphology, syntax, extractor, lang="ko"):
        self.knowledge = knowledge
        self.data_store = data_store
        self.reading = reading_engine
        self.morphology = morphology
        self.syntax = syntax
        self.extractor = extractor
        self.lang = lang
        self.learning_log = []

    def learn_from_query(self, query, max_sources=3):
        """쿼리로 웹 학습."""
        result = {
            "query": query,
            "sources": 0,
            "facts": 0,
            "sentences": 0,
        }

        # 1. Wikipedia 요약 시도
        summary = fetch_wikipedia_summary(query, self.lang)
        if summary and summary.get("snippet"):
            content = summary["snippet"]
            self.data_store.add_document(
                content=content,
                source=f"wikipedia_summary_{self.lang}",
                url=summary.get("url"),
                title=summary.get("title"),
            )
            r = self.reading.read(content, source="web_learner")
            result["sources"] += 1
            result["facts"] += r.get("facts", 0)
            result["sentences"] += r.get("sentences", 0)

        # 2. Wikipedia 검색
        if result["sources"] < max_sources:
            collector = WikipediaCollector(self.data_store, lang=self.lang)
            n = collector.collect(query, limit=max_sources)
            if n > 0:
                result["sources"] += n
                docs = self.data_store.get_documents(limit=10)
                for doc in docs[:n]:
                    r = self.reading.read(doc["content"][:5000], source="web_learner")
                    result["facts"] += r.get("facts", 0)
                    result["sentences"] += r.get("sentences", 0)

        # 3. 웹 검색 (선택)
        if result["sources"] < max_sources:
            try:
                search_results = web_search(query, limit=2)
                for sr in search_results[:2]:
                    snippet = sr.get("snippet", "")
                    if len(snippet) > 50:
                        r = self.reading.read(snippet, source="web_search")
                        result["facts"] += r.get("facts", 0)
                        result["sentences"] += r.get("sentences", 0)
                        result["sources"] += 1
            except Exception:
                pass

        self.learning_log.append(result)
        return result

    def learn_from_url(self, url):
        """특정 URL에서 학습."""
        from .data_collector import WebCollector
        collector = WebCollector(self.data_store, respect_robots=True)
        ok = collector.collect(url)
        if not ok:
            return {"error": "수집 실패", "url": url}

        docs = self.data_store.get_documents(limit=5)
        if not docs:
            return {"error": "문서 없음"}

        doc = docs[0]
        r = self.reading.read(doc["content"][:5000], source=f"url:{url}")
        return {
            "url": url,
            "facts": r.get("facts", 0),
            "sentences": r.get("sentences", 0),
        }

    def auto_learn_gaps(self, max_gaps=3):
        """지식 공백 자동 학습."""
        from .curiosity import CuriosityEngine
        curiosity = CuriosityEngine(self.knowledge, None)
        gaps = curiosity.find_gaps(limit=max_gaps)

        results = []
        for gap in gaps:
            concept = gap.get("concept") or gap.get("subject")
            if not concept:
                continue
            r = self.learn_from_query(concept, max_sources=2)
            results.append(r)

        return {
            "gaps_processed": len(results),
            "total_facts": sum(r["facts"] for r in results),
            "details": results,
        }

    def stats(self):
        return {
            "total_learnings": len(self.learning_log),
            "total_facts": sum(r["facts"] for r in self.learning_log),
            "recent": self.learning_log[-1] if self.learning_log else None,
        }