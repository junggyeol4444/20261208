"""FAQ 수집기.

FAQ HTML 페이지에서 Q&A 쌍을 추출하고 학습한다.

지원 구조 (HTML 스펙, 언어 무관):
- <details><summary>Q</summary>A</details>
- <dl><dt>Q</dt><dd>A</dd></dl>

추출된 Q&A는:
1. knowledge_store.qa_pairs에 저장
2. question_learner에 관찰됨 (질문/답변 패턴 학습)
3. data_store에 저장 (Transformer 학습용)
"""
import urllib.parse
import urllib.request
import urllib.robotparser
from html.parser import HTMLParser

from .data_collector import USER_AGENT


_SKIP_TAGS = frozenset({"script", "style", "noscript"})


class FAQParser(HTMLParser):
    """FAQ HTML에서 Q&A 쌍 추출."""

    def __init__(self):
        super().__init__()
        self.pairs = []
        self._skip_depth = 0

        # <details><summary> 구조
        self._in_details = False
        self._in_summary = False
        self._q = None
        self._a_parts = []

        # <dl><dt><dd> 구조
        self._in_dl = False
        self._in_dt = False
        self._in_dd = False

        self._buf = []

    def handle_starttag(self, tag, attrs):
        t = (tag or "").lower()
        if t in _SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if t == "details":
            self._in_details = True
            self._q = None
            self._a_parts = []
        elif t == "summary" and self._in_details:
            self._in_summary = True
            self._buf = []
        elif t == "dl":
            self._in_dl = True
        elif t == "dt" and self._in_dl:
            self._in_dt = True
            self._buf = []
        elif t == "dd" and self._in_dl:
            self._in_dd = True
            self._buf = []

    def handle_endtag(self, tag):
        t = (tag or "").lower()
        if t in _SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return
        if t == "details" and self._in_details:
            if self._q and self._a_parts:
                a = " ".join(self._a_parts).strip()
                if a:
                    self.pairs.append((self._q, a))
            self._in_details = False
            self._q = None
            self._a_parts = []
        elif t == "summary" and self._in_summary:
            self._q = " ".join(self._buf).strip()
            self._in_summary = False
            self._buf = []
        elif t == "dl" and self._in_dl:
            self._in_dl = False
        elif t == "dt" and self._in_dt:
            self._q = " ".join(self._buf).strip()
            self._in_dt = False
            self._buf = []
        elif t == "dd" and self._in_dd:
            a = " ".join(self._buf).strip()
            self._in_dd = False
            self._buf = []
            if self._q and a:
                self.pairs.append((self._q, a))
                self._q = None

    def handle_data(self, data):
        if self._skip_depth > 0:
            return
        s = data.strip()
        if not s:
            return
        if self._in_summary or self._in_dt or self._in_dd:
            self._buf.append(s)
        elif self._in_details and self._q and not self._in_summary:
            self._a_parts.append(s)


class FAQCollector:
    """FAQ 페이지에서 Q&A 쌍 수집 + 학습."""

    def __init__(self, data_store, knowledge_store, question_learner,
                 respect_robots=True):
        self.data_store = data_store
        self.knowledge_store = knowledge_store
        self.question_learner = question_learner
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

    def _fetch_html(self, url):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.read().decode("utf-8", errors="ignore")
        except Exception as e:
            print(f"[FAQCollector] fetch failed: {e}")
            return None

    def collect(self, url):
        """URL에서 FAQ 수집. 반환: 저장된 Q&A 쌍 수."""
        if not self._can_fetch(url):
            print(f"[FAQCollector] blocked by robots.txt: {url}")
            return 0
        html = self._fetch_html(url)
        if not html:
            return 0
        parser = FAQParser()
        try:
            parser.feed(html)
        except Exception as e:
            print(f"[FAQCollector] parse failed: {e}")
            return 0
        pairs = parser.pairs
        if not pairs:
            return 0
        stored = 0
        for q, a in pairs:
            if len(q) < 5 or len(a) < 10:
                continue
            self.knowledge_store.add_qa_pair(
                q, a, source=url, confidence=0.7
            )
            self.question_learner.observe_question(q)
            self.question_learner.observe_answer(a)
            self.data_store.add_document(
                content=f"Q: {q}\nA: {a}",
                source="faq",
                url=url,
                title=q[:80],
            )
            stored += 1
        return stored