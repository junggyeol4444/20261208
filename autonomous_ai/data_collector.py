"""데이터 수집기.

WikipediaCollector: Wikipedia API에서 수집 (robots.txt 준수).
WebCollector: 임의 URL에서 수집 (robots.txt 기본 준수, 오버라이드 옵션).
"""
import json
import time
import urllib.parse
import urllib.request
import urllib.robotparser

from .data_store import DataStore


USER_AGENT = "AutonomousAI-ResearchBot/1.0 (educational; respects robots.txt)"


class WikipediaCollector:
    """Wikipedia API에서 수집."""

    def __init__(self, data_store, lang):
        self.data_store = data_store
        self.lang = lang
        self.base_url = f"https://{lang}.wikipedia.org/w/api.php"

    def collect(self, query, limit=10):
        """query 관련 페이지 수집."""
        search_url = (
            f"{self.base_url}?action=query&list=search"
            f"&srsearch={urllib.parse.quote(query)}&srlimit={limit}&format=json"
        )
        try:
            req = urllib.request.Request(
                search_url, headers={"User-Agent": USER_AGENT}
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            print(f"[WikipediaCollector] search failed: {e}")
            return 0

        results = data.get("query", {}).get("search", [])
        collected = 0
        for item in results:
            title = item.get("title")
            if not title:
                continue
            if self._collect_page(title):
                collected += 1
            time.sleep(0.1)

        return collected

    def collect_random(self, limit=5):
        """임의 Wikipedia 문서 수집."""
        random_url = (
            f"{self.base_url}?action=query&list=random"
            f"&rnlimit={limit}&rnnamespace=0&format=json"
        )
        try:
            req = urllib.request.Request(
                random_url, headers={"User-Agent": USER_AGENT}
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            print(f"[WikipediaCollector] random failed: {e}")
            return 0

        results = data.get("query", {}).get("random", [])
        collected = 0
        for item in results:
            title = item.get("title")
            if not title:
                continue
            if self._collect_page(title):
                collected += 1
            time.sleep(0.1)

        return collected

    def _collect_page(self, title):
        """페이지 본문 가져오기."""
        url = (
            f"{self.base_url}?action=query&prop=extracts&explaintext=1"
            f"&titles={urllib.parse.quote(title)}&format=json"
        )
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            print(f"[WikipediaCollector] page failed: {title} - {e}")
            return False

        pages = data.get("query", {}).get("pages", {})
        for page_id, page in pages.items():
            extract = page.get("extract", "")
            if not extract or len(extract) < 100:
                return False
            doc_id = self.data_store.add_document(
                content=extract[:10000],
                source=f"wikipedia_{self.lang}",
                url=f"https://{self.lang}.wikipedia.org/wiki/{urllib.parse.quote(title)}",
                title=title,
            )
            return doc_id is not None
        return False


class WebCollector:
    """임의 URL에서 수집 (robots.txt 기본 준수, 오버라이드 옵션)."""

    def __init__(self, data_store, respect_robots=True):
        self.data_store = data_store
        self.respect_robots = respect_robots
        self._robots_cache = {}

    def _can_fetch(self, url):
        if not self.respect_robots:
            return True
        parsed = urllib.parse.urlparse(url)
        robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
        if robots_url not in self._robots_cache:
            rp = urllib.robotparser.RobotFileParser()
            rp.set_url(robots_url)
            try:
                rp.read()
            except Exception:
                rp = None
            self._robots_cache[robots_url] = rp
        rp = self._robots_cache[robots_url]
        if rp is None:
            return False
        return rp.can_fetch(USER_AGENT, url)

    def collect(self, url):
        if not self._can_fetch(url):
            print(f"[WebCollector] blocked by robots.txt: {url}")
            return False
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=10) as resp:
                html = resp.read().decode("utf-8", errors="ignore")
        except Exception as e:
            print(f"[WebCollector] fetch failed: {e}")
            return False

        from .parser import PageParser
        parser = PageParser(base_url=url)
        parser.feed(html)
        tokens, links, sentences = parser.parse()
        content = " ".join(sentences)
        if len(content) < 100:
            return False

        doc_id = self.data_store.add_document(
            content=content[:10000],
            source="web",
            url=url,
            title=url[:80],
        )
        return doc_id is not None