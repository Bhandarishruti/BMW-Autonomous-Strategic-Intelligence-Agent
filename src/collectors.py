"""Live data collectors — unified schema for all 6 sources.

Sources:
1. BMW PressClub   — official press releases
2. RSS Feeds       — industry & financial news + Google News + Bing News
3. Wikipedia       — background knowledge & competitive context
4. Yahoo Finance   — financial press coverage
5. NewsAPI         — broad aggregated news (free API key)
6. HackerNews      — tech community public sentiment (no auth needed)
"""
import os
import time
import feedparser
import requests
from bs4 import BeautifulSoup
from datetime import datetime
from .utils import doc_hash, clean_text, iso_now

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; BMWStrategyBot/0.1; educational)"
}

# ---------- 1. BMW PressClub ----------
PRESSCLUB_URLS = [
    "https://www.press.bmwgroup.com/global/article/list?language=en",
    "https://www.press.bmwgroup.com/global/article/list",
    "https://www.press.bmwgroup.com/global",
]

def collect_pressclub(base_url: str, pages: int = 3, max_docs: int = 60) -> list:
    docs = []
    urls_to_try = PRESSCLUB_URLS + [base_url]
    working_base = None
    r = None
    for candidate in urls_to_try:
        try:
            r = requests.get(candidate, headers=HEADERS, timeout=20)
            if r.status_code == 200:
                working_base = candidate
                break
        except Exception:
            continue
    if not working_base or r is None:
        print("[pressclub] all URLs failed, using RSS fallback")
        return _collect_pressclub_rss_fallback(max_docs)
    try:
        soup = BeautifulSoup(r.text, "lxml")
        links = set()
        for a in soup.find_all("a", href=True):
            href = a["href"]
            if any(p in href for p in ["/article/detail/", "/pressRelease/detail/", "/article/"]):
                if href.startswith("/"):
                    href = "https://www.press.bmwgroup.com" + href
                if href.startswith("http"):
                    links.add(href)
        if not links:
            return _collect_pressclub_rss_fallback(max_docs)
        for url in list(links)[:max_docs]:
            try:
                rr = requests.get(url, headers=HEADERS, timeout=20)
                rr.raise_for_status()
                s = BeautifulSoup(rr.text, "lxml")
                title = s.find("h1") or s.find("title")
                title_text = title.get_text(strip=True) if title else ""
                body = clean_text(" ".join(p.get_text(" ", strip=True) for p in s.find_all("p")))
                if len(body) < 200:
                    continue
                docs.append({
                    "id": doc_hash(title_text + body[:500]),
                    "source": "pressclub",
                    "source_detail": "BMW Group PressClub",
                    "title": title_text,
                    "text": body[:5000],
                    "url": url,
                    "published": "",
                    "collected_at": iso_now(),
                })
                time.sleep(0.5)
            except Exception as e:
                print(f"  [pressclub] skip {url}: {e}")
    except Exception as e:
        print(f"[pressclub] parse failed: {e}")
        return _collect_pressclub_rss_fallback(max_docs)
    if not docs:
        return _collect_pressclub_rss_fallback(max_docs)
    print(f"[pressclub] collected {len(docs)}")
    return docs

def _collect_pressclub_rss_fallback(max_docs: int = 40) -> list:
    docs = []
    for url in ["https://www.press.bmwgroup.com/global/rss/pressReleases.rss"]:
        try:
            r = requests.get(url, headers=HEADERS, timeout=20)
            if r.status_code != 200:
                continue
            parsed = feedparser.parse(r.text)
            for entry in parsed.entries[:max_docs]:
                title = entry.get("title", "")
                text = clean_text(entry.get("summary", "") or entry.get("description", ""))
                if len(text) < 50:
                    continue
                docs.append({
                    "id": doc_hash(title + text[:400]),
                    "source": "pressclub",
                    "source_detail": "BMW Group PressClub RSS",
                    "title": title,
                    "text": text[:4000],
                    "url": entry.get("link", url),
                    "published": "",
                    "collected_at": iso_now(),
                })
        except Exception as e:
            print(f"  [pressclub fallback] {url}: {e}")
    print(f"[pressclub-fallback] collected {len(docs)}")
    return docs

# ---------- 2. RSS Feeds ----------
def collect_rss(feeds: list, company_keywords: list, max_per_feed: int = 40) -> list:
    docs = []
    kw_lower = [k.lower() for k in company_keywords]
    for feed_url in feeds:
        try:
            parsed = feedparser.parse(feed_url)
            feed_name = parsed.feed.get("title", feed_url)
            for entry in parsed.entries[:max_per_feed * 3]:
                title = entry.get("title", "")
                summary = clean_text(entry.get("summary", "") or entry.get("description", ""))
                blob = (title + " " + summary).lower()
                if not any(k in blob for k in kw_lower):
                    continue
                published = ""
                if entry.get("published_parsed"):
                    try:
                        published = datetime(*entry.published_parsed[:6]).isoformat()
                    except Exception:
                        pass
                docs.append({
                    "id": doc_hash(title + summary[:400]),
                    "source": "rss",
                    "source_detail": feed_name,
                    "title": title,
                    "text": summary[:5000],
                    "url": entry.get("link", ""),
                    "published": published,
                    "collected_at": iso_now(),
                })
                if len([d for d in docs if d["source_detail"] == feed_name]) >= max_per_feed:
                    break
        except Exception as e:
            print(f"[rss] {feed_url} failed: {e}")
    print(f"[rss] collected {len(docs)}")
    return docs

# ---------- 3. Wikipedia ----------
def collect_wikipedia(topics: list, max_docs: int = 60) -> list:
    docs = []
    sections_url = "https://en.wikipedia.org/w/api.php"
    for topic in topics[:max_docs]:
        try:
            params = {
                "action": "query",
                "titles": topic,
                "prop": "extracts",
                "exintro": False,
                "explaintext": True,
                "exsectionformat": "plain",
                "format": "json",
                "redirects": 1,
            }
            r = requests.get(sections_url, params=params, headers=HEADERS, timeout=20)
            r.raise_for_status()
            data = r.json()
            pages = data.get("query", {}).get("pages", {})
            for page_id, page in pages.items():
                if page_id == "-1":
                    continue
                title = page.get("title", topic)
                text = clean_text(page.get("extract", ""))
                if len(text) < 200:
                    continue
                chunks = [text[i:i+1500] for i in range(0, min(len(text), 6000), 1500)]
                for i, chunk in enumerate(chunks):
                    if len(chunk.strip()) < 100:
                        continue
                    docs.append({
                        "id": doc_hash(title + str(i) + chunk[:300]),
                        "source": "wikipedia",
                        "source_detail": f"Wikipedia: {title}",
                        "title": title + (f" (part {i+1})" if i > 0 else ""),
                        "text": chunk,
                        "url": f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}",
                        "published": "",
                        "collected_at": iso_now(),
                    })
            time.sleep(1.5)
        except Exception as e:
            print(f"  [wikipedia] '{topic}' failed: {e}")
    print(f"[wikipedia] collected {len(docs)} chunks from {len(topics)} topics")
    return docs

# ---------- 4. Yahoo Finance ----------
def collect_yahoo_finance(ticker: str, max_docs: int = 30) -> list:
    docs = []
    for t in [ticker, "BMW", "BMWYY"]:
        try:
            import yfinance as yf
            tk = yf.Ticker(t)
            news = tk.news or []
            if not news:
                continue
            for item in news[:max_docs]:
                content = item.get("content", item) if isinstance(item, dict) else {}
                if isinstance(content, dict):
                    title = content.get("title", "") or item.get("title", "")
                    summary = clean_text(content.get("summary", "") or content.get("description", "") or item.get("summary", ""))
                    url = ""
                    if isinstance(content.get("canonicalUrl"), dict):
                        url = content["canonicalUrl"].get("url", "")
                    url = url or content.get("link", "") or item.get("link", "")
                    published = content.get("pubDate", "") or item.get("providerPublishTime", "")
                    if isinstance(published, (int, float)):
                        published = datetime.utcfromtimestamp(published).isoformat()
                else:
                    title = item.get("title", "")
                    summary = clean_text(item.get("summary", ""))
                    url = item.get("link", "")
                    published = item.get("providerPublishTime", "")
                    if isinstance(published, (int, float)):
                        published = datetime.utcfromtimestamp(published).isoformat()
                text = (title + " " + summary).strip()
                if len(text) < 50:
                    continue
                docs.append({
                    "id": doc_hash(text[:600]),
                    "source": "yahoo",
                    "source_detail": f"Yahoo Finance ({t})",
                    "title": title,
                    "text": text[:3000],
                    "url": url,
                    "published": str(published),
                    "collected_at": iso_now(),
                })
            if docs:
                break
        except Exception as e:
            print(f"  [yahoo] ticker {t} failed: {e}")
    if not docs:
        try:
            parsed = feedparser.parse("https://feeds.finance.yahoo.com/rss/2.0/headline?s=BMW.DE&region=US&lang=en-US")
            for entry in parsed.entries[:max_docs]:
                title = entry.get("title", "")
                text = clean_text(entry.get("summary", ""))
                if len(text) < 30:
                    text = title
                if len(text) < 30:
                    continue
                docs.append({
                    "id": doc_hash(title + text[:400]),
                    "source": "yahoo",
                    "source_detail": "Yahoo Finance RSS",
                    "title": title,
                    "text": (title + " " + text)[:3000],
                    "url": entry.get("link", ""),
                    "published": "",
                    "collected_at": iso_now(),
                })
        except Exception as e:
            print(f"  [yahoo-rss] failed: {e}")
    print(f"[yahoo] collected {len(docs)}")
    return docs

# ---------- 5. NewsAPI ----------
def collect_newsapi(query: str, api_key: str = None, max_docs: int = 50) -> list:
    api_key = api_key or os.getenv("NEWSAPI_KEY", "")
    if not api_key:
        print("[newsapi] no API key found in NEWSAPI_KEY, skipping")
        return []
    docs = []
    try:
        r = requests.get(
            "https://newsapi.org/v2/everything",
            params={"q": query, "language": "en", "sortBy": "publishedAt", "pageSize": min(max_docs, 100), "apiKey": api_key},
            headers=HEADERS, timeout=20,
        )
        r.raise_for_status()
        data = r.json()
        if data.get("status") != "ok":
            print(f"[newsapi] API error: {data.get('message','unknown')}")
            return []
        for article in data.get("articles", []):
            title = article.get("title") or ""
            description = clean_text(article.get("description") or "")
            content = clean_text(article.get("content") or "")
            text = (title + ". " + (content if len(content) > len(description) else description)).strip()
            if len(text) < 80:
                continue
            docs.append({
                "id": doc_hash(text[:600]),
                "source": "newsapi",
                "source_detail": (article.get("source") or {}).get("name", "NewsAPI"),
                "title": title,
                "text": text[:4000],
                "url": article.get("url", ""),
                "published": article.get("publishedAt", ""),
                "collected_at": iso_now(),
            })
    except Exception as e:
        print(f"[newsapi] failed: {e}")
    print(f"[newsapi] collected {len(docs)}")
    return docs

# ---------- 6. HackerNews (public/tech community sentiment) ----------
def collect_hackernews(query: str, max_docs: int = 30) -> list:
    """HackerNews Algolia API — free, no auth, no rate limits.
    Captures tech community public sentiment on BMW's software,
    EV strategy, and autonomous driving.
    """
    docs = []
    try:
        r = requests.get(
            "https://hn.algolia.com/api/v1/search",
            params={"query": query, "tags": "story", "hitsPerPage": max_docs},
            headers=HEADERS, timeout=20,
        )
        r.raise_for_status()
        for hit in r.json().get("hits", []):
            title = hit.get("title", "")
            text = clean_text(hit.get("story_text") or title)
            if len(text) < 30:
                text = title
            if len(text) < 30:
                continue
            docs.append({
                "id": doc_hash(title + text[:400]),
                "source": "hackernews",
                "source_detail": "HackerNews",
                "title": title,
                "text": (title + " " + text)[:3000],
                "url": hit.get("url") or f"https://news.ycombinator.com/item?id={hit.get('objectID','')}",
                "published": hit.get("created_at", ""),
                "collected_at": iso_now(),
            })
    except Exception as e:
        print(f"[hackernews] failed: {e}")
    print(f"[hackernews] collected {len(docs)}")
    return docs

def deduplicate(docs: list) -> list:
    seen_ids, seen_titles, out = set(), set(), []
    for d in docs:
        if d["id"] in seen_ids:
            continue
        title_key = (d.get("title", "") or "")[:80].lower().strip()
        if title_key and title_key in seen_titles:
            continue
        seen_ids.add(d["id"])
        if title_key:
            seen_titles.add(title_key)
        out.append(d)
    return out
