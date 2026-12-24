"""HTML 파서.

하드코딩된 한국어 조사/노이즈 없음.
형태소 학습기(morphology.py)가 조사를 학습하고 처리.
"""
from html.parser import HTMLParser
import re
from urllib.parse import urljoin, urlparse

# HTML 구조적 태그 (HTML 스펙에 정의됨, 학습 대상 아님)
_SKIP_TAGS = frozenset({
    "script", "style", "noscript", "svg",
    "nav", "footer", "header", "aside",
    "form", "menu", "button", "input",
    "select", "textarea", "iframe",
})


def tokenize_stream(text):
    """본문 텍스트에서 학습용 토큰 리스트를 추출한다.

    한국어 조사는 제거하지 않음. 형태소 학습기가 처리.
    """
    if not text:
        return []
    cleaned = re.sub(r"\[\d+\]", " ", str(text))
    raw_tokens = re.findall(r"[가-힣A-Za-z0-9_]{2,}", cleaned)
    tokens = []
    for tok in raw_tokens:
        low = tok.lower()
        if low in ("http", "https", "www", "html", "php", "wiki"):
            continue
        if tok.isdigit() and len(tok) > 4:
            continue
        if tok.isascii():
            tokens.append(low)
        else:
            tokens.append(tok)
    return tokens


def extract_sentences(text, max_sentences=25):
    """비서형 요약 및 지식 브리핑용 핵심 문장 목록을 추출한다."""
    if not text:
        return []
    cleaned = re.sub(r"\[\d+\]", " ", str(text))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    candidates = []
    seen = set()
    for p in parts:
        s = p.strip()
        if len(s) < 12 or len(s) > 280:
            continue
        if s in seen:
            continue
        seen.add(s)
        tok_count = len(tokenize_stream(s))
        if tok_count < 3:
            continue
        score = min(1.0, tok_count / 12.0) + (0.2 if len(s) >= 28 else 0.0)
        candidates.append((score, len(candidates), s))
    candidates.sort(key=lambda item: (-item[0], item[1]))
    top = sorted(candidates[:max_sentences], key=lambda item: item[1])
    return [s for _, _, s in top]


class PageParser(HTMLParser):
    """HTML에서 본문 텍스트, 핵심 문장, 앵커 링크를 추출한다."""

    def __init__(self, base_url=None):
        super().__init__()
        self.base_url = base_url
        self.skip_depth = 0
        self.in_anchor = False
        self.current_href = None
        self.anchor_buf = []
        self.text_buf = []
        self.links = []

    def handle_starttag(self, tag, attrs):
        t = (tag or "").lower()
        if t in _SKIP_TAGS:
            self.skip_depth += 1
            return
        if self.skip_depth > 0:
            return
        if t == "a":
            href = None
            for k, v in attrs:
                if k and k.lower() == "href" and v:
                    raw_href = v.split("#")[0].strip()
                    if not raw_href or raw_href.lower().startswith(
                        ("javascript:", "mailto:", "tel:")
                    ):
                        continue
                    resolved = (
                        urljoin(self.base_url, raw_href) if self.base_url else raw_href
                    )
                    parsed = urlparse(resolved)
                    if parsed.scheme in ("http", "https"):
                        href = resolved
                        break
            if href:
                self.in_anchor = True
                self.current_href = href
                self.anchor_buf = []

    def handle_endtag(self, tag):
        t = (tag or "").lower()
        if t in _SKIP_TAGS and self.skip_depth > 0:
            self.skip_depth -= 1
            return
        if self.skip_depth > 0:
            return
        if t == "a" and self.in_anchor:
            anchor_txt = re.sub(r"\s+", " ", " ".join(self.anchor_buf)).strip()
            if anchor_txt:
                self.links.append((self.current_href, anchor_txt))
            self.in_anchor = False
            self.current_href = None
            self.anchor_buf = []

    def handle_data(self, data):
        if self.skip_depth > 0:
            return
        s = re.sub(r"\s+", " ", data).strip()
        if len(s) >= 2:
            self.text_buf.append(s)
            if self.in_anchor:
                self.anchor_buf.append(s)

    def parse(self):
        full_text = " ".join(self.text_buf)
        tokens = tokenize_stream(full_text)
        sentences = extract_sentences(full_text)
        parsed_links = []
        seen_urls = set()
        for url, atxt in self.links:
            if url in seen_urls:
                continue
            seen_urls.add(url)
            atoks = tokenize_stream(atxt)
            parsed_links.append((url, atoks, atxt[:80]))
        return tokens, parsed_links, sentences