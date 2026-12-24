"""웹 검색 + HTML 정제 + robots.txt 준수 + 도메인 레이트리밋.

하드코딩된 질의 템플릿 없음. QueryLearner가 질의 패턴을 학습.
"""
import email.utils
import hashlib
from html import unescape
import json
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser

from .hypothesis import HypothesisStore

USER_AGENT = "AutonomousAI-ResearchBot/5.0 (polite; respects robots.txt)"

_TRACKING_QUERY_PARAMS = frozenset({
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "gclid", "fbclid", "ref", "source",
})


def normalize_url(url):
    raw = (url or "").strip()
    if not raw:
        return ""
    parsed = urllib.parse.urlparse(raw)
    scheme = (parsed.scheme or "https").lower()
    netloc = (parsed.netloc or "").lower()
    if not netloc:
        return raw
    path = re.sub(r"/{2,}", "/", parsed.path or "/")
    if len(path) > 1 and path.endswith("/"):
        path = path[:-1]
    qs_pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=False)
    filtered = sorted(
        (k, v) for k, v in qs_pairs
        if k.lower() not in _TRACKING_QUERY_PARAMS
    )
    query = urllib.parse.urlencode(filtered)
    return urllib.parse.urlunparse((scheme, netloc, path, "", query, ""))


def extract_domain(url):
    if not url:
        return ""
    try:
        netloc = urllib.parse.urlparse(url).netloc.lower()
        return netloc[4:] if netloc.startswith("www.") else netloc
    except ValueError:
        return ""


def content_sha256(text):
    norm = re.sub(r"\s+", " ", str(text or "")).strip().lower()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def clean_html_text(raw_html):
    if not raw_html:
        return ""
    txt = str(raw_html)
    txt = re.sub(r"<!--.*?-->", " ", txt, flags=re.DOTALL)
    txt = re.sub(
        r"<(script|style|noscript|svg|nav|footer|header|aside|form|button|iframe)[^>]*>.*?</\1>",
        " ", txt, flags=re.IGNORECASE | re.DOTALL,
    )
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = unescape(txt)
    return re.sub(r"\s+", " ", txt).strip()


_BLOCK_SPLIT_RE = re.compile(
    r"</?(?:article|main|section|div|p|blockquote|li|h[1-6]|tr|br)\b[^>]*>",
    re.IGNORECASE,
)
_LINK_RE = re.compile(r"<a\b[^>]*>(.*?)</a>", re.IGNORECASE | re.DOTALL)
_SENT_PUNCT_RE = re.compile(r"[.!?][\s\"')\]}]|[.!?]$")


def extract_main_content(raw_html, min_block_chars=24, max_chars=8000):
    if not raw_html:
        return ""
    txt = str(raw_html)
    txt = re.sub(r"<!--.*?-->", " ", txt, flags=re.DOTALL)
    txt = re.sub(
        r"<(script|style|noscript|svg|nav|footer|header|aside|form|button|iframe|select|menu)[^>]*>.*?</\1>",
        " ", txt, flags=re.IGNORECASE | re.DOTALL,
    )
    m_main = re.search(
        r"<(article|main)\b[^>]*>(.*?)</\1>",
        txt, flags=re.IGNORECASE | re.DOTALL,
    )
    candidate_html = m_main.group(2) if m_main else txt
    raw_blocks = _BLOCK_SPLIT_RE.split(candidate_html)
    scored_blocks = []
    seen_blocks = set()
    for blk in raw_blocks:
        if not blk or not blk.strip():
            continue
        link_matches = _LINK_RE.findall(blk)
        link_text_len = sum(
            len(re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", lm))).strip())
            for lm in link_matches
        )
        plain = unescape(re.sub(r"<[^>]+>", " ", blk))
        plain = re.sub(r"\s+", " ", plain).strip()
        total_len = len(plain)
        if total_len < min_block_chars:
            continue
        dedup_key = plain.lower()
        if dedup_key in seen_blocks:
            continue
        link_density = min(1.0, link_text_len / max(1, total_len))
        if link_density > 0.55 and len(link_matches) >= 2:
            continue
        sent_hits = len(_SENT_PUNCT_RE.findall(plain))
        punct_density = min(1.0, sent_hits / max(1.0, total_len / 40.0))
        score = total_len * (1.0 - 0.75 * link_density) * (0.65 + 0.55 * punct_density)
        if score >= 18.0:
            seen_blocks.add(dedup_key)
            scored_blocks.append((score, plain))
    if not scored_blocks:
        fallback = clean_html_text(candidate_html)
        return fallback[:max_chars]
    if len(scored_blocks) > 25:
        threshold = sorted((s for s, _ in scored_blocks), reverse=True)[24]
        kept = [p for s, p in scored_blocks if s >= threshold]
    else:
        kept = [p for _, p in scored_blocks]
    joined = " ".join(kept)
    return joined[:max_chars].strip()


def parse_retry_after(header_value, default_sec=1.0, max_sec=60.0):
    if header_value is None:
        return default_sec
    raw = str(header_value).strip()
    if not raw:
        return default_sec
    try:
        return max(0.0, min(max_sec, float(raw)))
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        wait = dt.timestamp() - time.time()
        return max(0.0, min(max_sec, wait))
    except (TypeError, ValueError, OverflowError):
        return default_sec


class DomainRateLimiter:
    def __init__(self, min_interval_sec=1.0, jitter_sec=0.25,
                 sleep_fn=None, time_fn=None, rng=None):
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self.jitter_sec = max(0.0, float(jitter_sec))
        self._sleep = sleep_fn if sleep_fn is not None else time.sleep
        self._now = time_fn if time_fn is not None else time.monotonic
        self._rng = rng if rng is not None else random.Random()
        self._last_request = {}
        self._blocked_until = {}
        self.waits = []

    def acquire(self, url):
        dom = extract_domain(url) or "_default"
        now = self._now()
        last = self._last_request.get(dom)
        wait = 0.0
        if last is not None and self.min_interval_sec > 0.0:
            jitter = (
                self._rng.uniform(0.0, self.jitter_sec)
                if self.jitter_sec > 0 else 0.0
            )
            target = last + self.min_interval_sec + jitter
            if target > now:
                wait = target - now
        until = self._blocked_until.get(dom, 0.0)
        if until > now:
            wait = max(wait, until - now)
        if wait > 0.0:
            self._sleep(wait)
            self.waits.append((dom, round(wait, 4)))
            now = self._now()
        self._last_request[dom] = now
        return round(wait, 4)

    def record_backoff(self, url, attempt=0, retry_after=None,
                       base_sec=1.0, max_sec=30.0):
        dom = extract_domain(url) or "_default"
        if retry_after is not None:
            delay = parse_retry_after(
                retry_after, default_sec=base_sec, max_sec=max_sec
            )
        else:
            delay = min(max_sec, base_sec * (2 ** max(0, int(attempt))))
        self._blocked_until[dom] = self._now() + delay
        return round(delay, 4)


class RobotsPolicy:
    def __init__(self, user_agent=USER_AGENT, ttl_sec=3600,
                 allow_on_unreachable=False, fetcher=None, time_fn=None):
        self.user_agent = user_agent
        self.ttl_sec = max(60, int(ttl_sec))
        self.allow_on_unreachable = bool(allow_on_unreachable)
        self._fetcher = fetcher
        self._now = time_fn if time_fn is not None else time.time
        self._cache = {}

    def _load_parser(self, robots_url):
        parser = urllib.robotparser.RobotFileParser()
        parser.set_url(robots_url)
        try:
            if self._fetcher is not None:
                raw = self._fetcher(robots_url)
                if raw is None:
                    return None
                parser.parse(str(raw).splitlines())
                return parser
            parser.read()
            return parser
        except (urllib.error.URLError, urllib.error.HTTPError,
                TimeoutError, OSError, ValueError):
            return None

    def can_fetch(self, url):
        raw = (url or "").strip()
        if not raw or raw.startswith("file://"):
            return True
        parsed = urllib.parse.urlparse(raw)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return False
        dom_key = f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"
        now = self._now()
        cached = self._cache.get(dom_key)
        if cached is not None and (now - cached[0]) < self.ttl_sec:
            parser = cached[1]
        else:
            robots_url = f"{dom_key}/robots.txt"
            parser = self._load_parser(robots_url)
            self._cache[dom_key] = (now, parser)
        if parser is None:
            return self.allow_on_unreachable
        try:
            return bool(parser.can_fetch(self.user_agent, raw))
        except Exception:
            return self.allow_on_unreachable

    def crawl_delay(self, url):
        parsed = urllib.parse.urlparse((url or "").strip())
        dom_key = f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"
        cached = self._cache.get(dom_key)
        if not cached or cached[1] is None:
            return None
        try:
            delay = cached[1].crawl_delay(self.user_agent)
            return float(delay) if delay is not None else None
        except Exception:
            return None


class DomainYieldTracker:
    """도메인 수익성 추적 (가설 기반).

    기존(통계): hit_rate, novelty 평균, err_drop 평균
    신규(가설): "도메인 D는 유용하다" 가설 → 예측 → 검증 → 수정

    가설:
    - kind="domain_useful", content={"domain": D}
    - kind="domain_useless", content={"domain": D}

    점수:
    - 통계적 비율 아님.
    - 활성 "유용" 가설이 있으면 0.8, "무용" 가설이 있으면 0.2, 없으면 0.5.
    """

    def __init__(self, max_domains=120, hypothesis_store=None):
        self.max_domains = max_domains
        self.store = hypothesis_store or HypothesisStore("hypotheses.db")
        self._owns_store = hypothesis_store is None

    def record(self, url, useful=False, novelty=0.0, err_delta=0.0):
        """도메인 결과 기록 → 가설 등록."""
        dom = extract_domain(url)
        if not dom:
            return

        if useful:
            existing = self.store.find_matching(
                kind="domain_useful",
                predicate=lambda c, d=dom: c.get("domain") == d,
                status="active",
            )
            if not existing:
                self.store.add_hypothesis(
                    kind="domain_useful",
                    content={"domain": dom},
                    created_from={
                        "source": "search_result",
                        "url": url[:200],
                    },
                )
        else:
            existing = self.store.find_matching(
                kind="domain_useless",
                predicate=lambda c, d=dom: c.get("domain") == d,
                status="active",
            )
            if not existing:
                self.store.add_hypothesis(
                    kind="domain_useless",
                    content={"domain": dom},
                    created_from={
                        "source": "search_result",
                        "url": url[:200],
                    },
                )

    def score_domain(self, url):
        """도메인 점수 (구조적).

        활성 "유용" 가설 있으면 0.8, "무용" 가설 있으면 0.2, 없으면 0.5.
        """
        dom = extract_domain(url)
        if not dom:
            return 0.5

        useful = self.store.find_matching(
            kind="domain_useful",
            predicate=lambda c, d=dom: c.get("domain") == d,
            status="active",
        )
        if useful:
            return 0.8

        useless = self.store.find_matching(
            kind="domain_useless",
            predicate=lambda c, d=dom: c.get("domain") == d,
            status="active",
        )
        if useless:
            return 0.2

        return 0.5

    def rank_results(self, results):
        if not results:
            return []
        indexed = [
            (self.score_domain(item.get("url", "")), -idx, item)
            for idx, item in enumerate(results)
        ]
        indexed.sort(key=lambda t: (t[0], t[1]), reverse=True)
        return [item for _, _, item in indexed]

    def correct(self, url, useful):
        """사용자 정정: 이 도메인은 유용하다/아니다."""
        dom = extract_domain(url)
        if not dom:
            return {"corrected": False}

        if useful:
            useless_hyps = self.store.find_matching(
                kind="domain_useless",
                predicate=lambda c, d=dom: c.get("domain") == d,
                status="active",
            )
            for h in useless_hyps:
                self.store.update_status(h.id, "retired")
                self.store.record_repair(
                    h.id, "retire", h.content, None,
                    "user correction: domain is useful",
                )
            useful_hyps = self.store.find_matching(
                kind="domain_useful",
                predicate=lambda c, d=dom: c.get("domain") == d,
                status=None,
            )
            if not useful_hyps:
                self.store.add_hypothesis(
                    kind="domain_useful",
                    content={"domain": dom},
                    created_from={"source": "user_correction"},
                )
            elif useful_hyps[0].status != "active":
                self.store.update_status(useful_hyps[0].id, "active")
                self.store.record_repair(
                    useful_hyps[0].id, "adjust",
                    useful_hyps[0].content, None,
                    "user correction: domain is useful",
                )
        else:
            useful_hyps = self.store.find_matching(
                kind="domain_useful",
                predicate=lambda c, d=dom: c.get("domain") == d,
                status="active",
            )
            for h in useful_hyps:
                self.store.update_status(h.id, "retired")
                self.store.record_repair(
                    h.id, "retire", h.content, None,
                    "user correction: domain is useless",
                )
            useless_hyps = self.store.find_matching(
                kind="domain_useless",
                predicate=lambda c, d=dom: c.get("domain") == d,
                status=None,
            )
            if not useless_hyps:
                self.store.add_hypothesis(
                    kind="domain_useless",
                    content={"domain": dom},
                    created_from={"source": "user_correction"},
                )
            elif useless_hyps[0].status != "active":
                self.store.update_status(useless_hyps[0].id, "active")
                self.store.record_repair(
                    useless_hyps[0].id, "adjust",
                    useless_hyps[0].content, None,
                    "user correction: domain is useless",
                )

        return {"corrected": True, "domain": dom, "useful": useful}

    def to_dict(self):
        useful = self.store.find_matching(
            kind="domain_useful",
            predicate=lambda c: bool(c.get("domain")),
            status="active",
        )
        useless = self.store.find_matching(
            kind="domain_useless",
            predicate=lambda c: bool(c.get("domain")),
            status="active",
        )
        return {
            "useful_domains": [h.content["domain"] for h in useful],
            "useless_domains": [h.content["domain"] for h in useless],
        }

    @classmethod
    def from_dict(cls, data, max_domains=120, hypothesis_store=None):
        tracker = cls(
            max_domains=max_domains,
            hypothesis_store=hypothesis_store,
        )
        if not isinstance(data, dict):
            return tracker
        for dom in data.get("useful_domains", []):
            existing = tracker.store.find_matching(
                kind="domain_useful",
                predicate=lambda c, d=dom: c.get("domain") == d,
                status=None,
            )
            if not existing:
                tracker.store.add_hypothesis(
                    kind="domain_useful",
                    content={"domain": dom},
                    created_from={"source": "restore"},
                )
        for dom in data.get("useless_domains", []):
            existing = tracker.store.find_matching(
                kind="domain_useless",
                predicate=lambda c, d=dom: c.get("domain") == d,
                status=None,
            )
            if not existing:
                tracker.store.add_hypothesis(
                    kind="domain_useless",
                    content={"domain": dom},
                    created_from={"source": "restore"},
                )
        return tracker

    def close(self):
        if self._owns_store:
            self.store.close()


def _http_get_text(url, timeout=8, accept="text/html,application/xhtml+xml,*/*",
                   retries=2, rate_limiter=None, robots_policy=None,
                   respect_robots=True):
    if respect_robots and robots_policy is not None:
        if not robots_policy.can_fetch(url):
            raise PermissionError(f"Blocked by robots.txt: {url}")
    last_err = None
    for attempt in range(retries + 1):
        if rate_limiter is not None:
            rate_limiter.acquire(url)
        req = urllib.request.Request(url, headers={
            "User-Agent": USER_AGENT,
            "Accept": accept,
            "Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.8,en;q=0.7",
        })
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                charset = resp.headers.get_content_charset() or "utf-8"
                try:
                    return raw.decode(charset, errors="ignore")
                except LookupError:
                    return raw.decode("utf-8", errors="ignore")
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                retry_after = e.headers.get("Retry-After") if e.headers else None
                if rate_limiter is not None:
                    rate_limiter.record_backoff(
                        url, attempt=attempt,
                        retry_after=retry_after, base_sec=1.0,
                    )
                else:
                    time.sleep(parse_retry_after(
                        retry_after, default_sec=0.5 * (2 ** attempt)
                    ))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last_err = e
            if attempt < retries:
                time.sleep(0.4 * (2 ** attempt))
    if last_err is not None:
        raise last_err
    return ""


def _clean_ddg_href(raw_href):
    if not raw_href:
        return None
    s = unescape(raw_href.strip())
    if s.startswith("//"):
        s = "https:" + s
    parsed = urllib.parse.urlparse(s)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        qs = urllib.parse.parse_qs(parsed.query)
        uddg = qs.get("uddg", [])
        if uddg:
            target = urllib.parse.unquote(uddg[0])
            if target.startswith(("http://", "https://")):
                return target
    if s.startswith(("http://", "https://")):
        return s
    return None


def search_duckduckgo(query, limit=5, timeout=8, rate_limiter=None,
                      robots_policy=None):
    q_enc = urllib.parse.quote(query)
    url = f"https://html.duckduckgo.com/html/?q={q_enc}"
    html = _http_get_text(
        url, timeout=timeout, retries=1,
        rate_limiter=rate_limiter, robots_policy=robots_policy,
        respect_robots=(robots_policy is not None),
    )
    results = []
    seen = set()
    link_pattern = re.compile(
        r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
        re.IGNORECASE | re.DOTALL,
    )
    snippet_pattern = re.compile(
        r'<a[^>]*class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</a>|'
        r'<div[^>]*class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</div>',
        re.IGNORECASE | re.DOTALL,
    )
    links = link_pattern.findall(html)
    snippets_raw = snippet_pattern.findall(html)
    snippets = [
        clean_html_text(g1 or g2 or "") for g1, g2 in snippets_raw
    ]
    for idx, (raw_href, raw_title) in enumerate(links):
        clean_url = _clean_ddg_href(raw_href)
        if not clean_url:
            continue
        norm_u = normalize_url(clean_url)
        if norm_u in seen:
            continue
        seen.add(norm_u)
        title = clean_html_text(raw_title or "") or clean_url
        snip = snippets[idx] if idx < len(snippets) else ""
        results.append({
            "title": title, "url": clean_url, "snippet": snip,
            "source": "duckduckgo",
        })
        if len(results) >= limit:
            break
    return results


def search_wikipedia(query, limit=4, timeout=7, rate_limiter=None,
                     robots_policy=None):
    results = []
    seen = set()
    for lang in ("ko", "en"):
        api_url = (
            f"https://{lang}.wikipedia.org/w/api.php?action=opensearch"
            f"&search={urllib.parse.quote(query)}&limit={limit}"
            f"&namespace=0&format=json"
        )
        try:
            raw = _http_get_text(
                api_url, timeout=timeout, accept="application/json,*/*",
                retries=1, rate_limiter=rate_limiter,
                robots_policy=robots_policy,
                respect_robots=(robots_policy is not None),
            )
            payload = json.loads(raw)
            if isinstance(payload, list) and len(payload) >= 4:
                titles = payload[1] or []
                descs = payload[2] or []
                urls = payload[3] or []
                for i, u in enumerate(urls):
                    if not u:
                        continue
                    norm_u = normalize_url(str(u))
                    if norm_u in seen:
                        continue
                    seen.add(norm_u)
                    t = titles[i] if i < len(titles) else query
                    d = descs[i] if i < len(descs) else ""
                    results.append({
                        "title": str(t), "url": str(u),
                        "snippet": str(d),
                        "source": f"wikipedia_{lang}",
                    })
                    if len(results) >= limit:
                        return results
        except (PermissionError, urllib.error.URLError,
                urllib.error.HTTPError, TimeoutError, ValueError, OSError):
            continue
    return results


def fetch_wikipedia_summary(title_or_query, lang, timeout=6,
                            rate_limiter=None, robots_policy=None):
    enc = urllib.parse.quote(
        str(title_or_query).strip().replace(" ", "_")
    )
    url = f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{enc}"
    try:
        raw = _http_get_text(
            url, timeout=timeout, accept="application/json,*/*",
            retries=0, rate_limiter=rate_limiter,
            robots_policy=robots_policy,
            respect_robots=(robots_policy is not None),
        )
        data = json.loads(raw)
        if isinstance(data, dict) and data.get("extract"):
            content_urls = (
                data.get("content_urls", {})
                .get("desktop", {})
                .get("page", "")
            )
            return {
                "title": str(data.get("title") or title_or_query),
                "url": str(
                    content_urls
                    or f"https://{lang}.wikipedia.org/wiki/{enc}"
                ),
                "snippet": str(data.get("extract") or ""),
                "source": f"wikipedia_summary_{lang}",
            }
    except (PermissionError, urllib.error.URLError,
            urllib.error.HTTPError, TimeoutError, ValueError, OSError):
        return None
    return None


def web_search(query, limit=5, timeout=8, domain_tracker=None,
               rate_limiter=None, robots_policy=None):
    q = (query or "").strip()
    if not q:
        return []
    combined = []
    seen_urls = set()
    try:
        for item in search_duckduckgo(
            q, limit=limit, timeout=timeout,
            rate_limiter=rate_limiter, robots_policy=robots_policy,
        ):
            nu = normalize_url(item["url"])
            if nu not in seen_urls:
                seen_urls.add(nu)
                combined.append(item)
    except (PermissionError, urllib.error.URLError,
            urllib.error.HTTPError, TimeoutError, ValueError, OSError):
        pass
    if len(combined) < limit:
        for item in search_wikipedia(
            q, limit=max(2, limit - len(combined)),
            timeout=min(timeout, 7),
            rate_limiter=rate_limiter, robots_policy=robots_policy,
        ):
            nu = normalize_url(item["url"])
            if nu not in seen_urls:
                seen_urls.add(nu)
                combined.append(item)
            if len(combined) >= limit:
                break
    if isinstance(domain_tracker, DomainYieldTracker):
        combined = domain_tracker.rank_results(combined)
    return combined[:limit]