"""Polite discovery and resumable capture from public news endpoints."""

from datetime import datetime
import gzip
import hashlib
from io import BytesIO
import json
import re
import time
from urllib.parse import urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser
from xml.etree import ElementTree

import requests
import trafilatura
from bs4 import BeautifulSoup

from demo.store import connect

AGENT = "KHDLResearchDemo"
MAX_BYTES = 12_000_000
ARTICLE_PATH = re.compile(
    r"(?:\.html?$|\.chn$|\.htm$|/\d{5,}/?$|[-/]\d{5,}(?:/|$)|-\d{8}[it]\d{5,}/?$)",
    re.I,
)


def checked_url(url, domain):
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").removeprefix("www.")
        if parts.scheme not in {"http", "https"} or host != domain or parts.username or parts.password:
            return None
        if parts.port not in {None, 80, 443}:
            return None
        return urlunsplit((parts.scheme, parts.netloc.lower(), parts.path or "/", parts.query, ""))
    except ValueError:
        return None


def date_value(value):
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).isoformat()
    except ValueError:
        return None


class Fetcher:
    def __init__(self, domain):
        self.domain = domain
        self.session = requests.Session()
        self.session.headers["User-Agent"] = f"{AGENT}/1.0"
        self.next_at = 0
        self.delay = 1.2
        self.robots = RobotFileParser()
        robots_url = f"https://{domain}/robots.txt"
        try:
            content, _ = self.fetch(robots_url, check_robots=False)
            self.robots.parse(content.decode("utf-8", errors="replace").splitlines())
        except requests.HTTPError as exc:
            if exc.response.status_code not in {404, 410}:
                raise
            self.robots.parse([])
        cadence = self.robots.request_rate(AGENT) or self.robots.request_rate("*")
        self.delay = max(self.delay, self.robots.crawl_delay(AGENT) or self.robots.crawl_delay("*") or 0)
        if cadence and cadence.requests > 0:
            self.delay = max(self.delay, cadence.seconds / cadence.requests)

    def fetch(self, url, check_robots=True):
        for _ in range(5):
            url = checked_url(url, self.domain)
            if not url:
                raise ValueError("Redirect outside configured domain")
            if check_robots and not self.robots.can_fetch(AGENT, url):
                raise PermissionError("Blocked by robots.txt")
            time.sleep(max(0, self.next_at - time.monotonic()))
            self.next_at = time.monotonic() + self.delay
            with self.session.get(url, timeout=(6, 14), allow_redirects=False, stream=True) as response:
                if response.is_redirect:
                    url = urljoin(url, response.headers["Location"])
                    continue
                response.raise_for_status()
                content = bytearray()
                for chunk in response.iter_content(65536):
                    content.extend(chunk)
                    if len(content) > MAX_BYTES:
                        raise ValueError("Response exceeds limit")
                if content[:2] == b"\x1f\x8b":
                    with gzip.GzipFile(fileobj=BytesIO(content)) as stream:
                        content = stream.read(MAX_BYTES + 1)
                    if len(content) > MAX_BYTES:
                        raise ValueError("Decompressed response exceeds limit")
                return bytes(content), url
        raise ValueError("Too many redirects")


def extract_article(content, url, domain):
    if content.lstrip().startswith((b"<?xml", b"<rss", b"<urlset", b"<sitemapindex")):
        return None
    soup = BeautifulSoup(content, "html.parser")
    def meta(*keys):
        for key in keys:
            tag = soup.find("meta", attrs={"property": key}) or soup.find("meta", attrs={"name": key})
            if tag and tag.get("content"):
                return str(tag["content"]).strip()
        return None

    ld = []
    for tag in soup.select('script[type="application/ld+json"]'):
        try:
            value = json.loads(tag.get_text())
        except (ValueError, TypeError):
            continue
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, dict):
                ld.extend(item.get("@graph", [item]))
    details = next((item for item in ld if isinstance(item, dict) and
                    "Article" in str(item.get("@type", ""))), {})
    heading = soup.find("h1")
    title = details.get("headline") or meta("og:title") or (heading.get_text(" ", strip=True) if heading else "")
    date = date_value(details.get("datePublished") or meta("article:published_time", "pubdate"))
    if not date:
        time_tag = soup.find("time", datetime=True)
        date = date_value(time_tag.get("datetime") if time_tag else None)
    if not isinstance(title, str) or not title.strip():
        return None
    if not details and not date and meta("og:type") != "article" and not ARTICLE_PATH.search(urlsplit(url).path):
        return None
    body = trafilatura.extract(content, url=url, favor_precision=True, include_comments=False,
                               include_tables=False, include_links=False) or ""
    if len(body.split()) < 65:
        return None
    canonical = soup.find("link", rel="canonical")
    canonical_url = checked_url(urljoin(url, canonical.get("href", "")), domain) if canonical else url
    canonical_url = canonical_url or url
    image = meta("og:image:secure_url", "og:image", "twitter:image")
    if image:
        image = urljoin(url, image)
        if urlsplit(image).scheme not in {"http", "https"}:
            image = None
    digest = hashlib.sha256(" ".join(body.casefold().split()).encode()).hexdigest()
    return (canonical_url, domain, title.strip(), body, date, image, meta("og:image:alt"), digest)


def discovery(content, url, domain):
    try:
        root = ElementTree.fromstring(content)
    except ElementTree.ParseError:
        root = None
    if root is not None:
        kind = root.tag.rsplit("}", 1)[-1]
        if kind == "sitemapindex":
            return [(item.text, "sitemap", None) for item in root.findall(".//{*}loc") if item.text]
        if kind == "urlset":
            return [(node.findtext("{*}loc"), "article", node.findtext(".//{*}publication_date"))
                    for node in root.findall("{*}url") if node.findtext("{*}loc")]
        if kind.lower() in {"rss", "feed"}:
            found = []
            for entry in [*root.findall(".//{*}item"), *root.findall(".//{*}entry")]:
                link = entry.find("{*}link")
                if link is not None and (link.text or link.get("href")):
                    found.append((link.get("href") or link.text, "article", None))
            return found
    soup = BeautifulSoup(content, "html.parser")
    headlines = soup.select("h2 a[href],h3 a[href],a[href]:has(h2),a[href]:has(h3)")
    patterned = [link for link in soup.select("a[href]")
                 if ARTICLE_PATH.search(urlsplit(link["href"]).path)]
    return [(absolute, "article", None) for link in [*headlines,*patterned]
            if (absolute := checked_url(urljoin(url, link["href"]), domain))
            and len(urlsplit(absolute).path.strip("/")) >= 12]


def seed(db, domain, feeds, fetcher):
    urls = [(f"https://{domain}/", "home")]
    urls.extend((f"https://{domain}{path}", "feed") for path in feeds)
    urls.extend((url, "sitemap") for url in fetcher.robots.site_maps() or [f"https://{domain}/sitemap.xml"])
    db.executemany("INSERT OR IGNORE INTO frontier(source,url,kind) VALUES (?,?,?)",
                   [(domain, url, kind) for url, kind in urls if checked_url(url, domain)])


def crawl(database, domain, feeds, mode, limit):
    if mode not in {"live", "backfill", "manual"} or limit < 1:
        raise ValueError("Invalid crawl mode or limit")
    with connect(database) as db:
        run_id = db.execute("INSERT INTO crawl_runs(source,mode) VALUES (?,?)", (domain, mode)).lastrowid
    saved = fetched = 0
    errors = []
    fetcher = None
    try:
        fetcher = Fetcher(domain)
        with connect(database) as db:
            seed(db, domain, feeds, fetcher)
        discovery_kinds = ("home", "feed") if mode == "live" else ("sitemap",)
        article_kinds = ("manual", "history_seed", "history", "article") if mode == "backfill" else ("manual", "article")
        discovery_budget = min(8, max(3, limit // 2)) if mode == "backfill" else max(3, limit // 2)
        stages = ((discovery_kinds, discovery_budget), (article_kinds, limit))
        if mode == "backfill":
            with connect(database) as db:
                enough_dated_urls = db.execute(
                    """SELECT 1 FROM frontier WHERE source=? AND kind='history_seed'
                       AND status='pending' AND next_at<=CURRENT_TIMESTAMP LIMIT 1 OFFSET ?""",
                    (domain, limit - 1),
                ).fetchone()
            if enough_dated_urls:
                stages = ((article_kinds, limit),)
        if mode == "manual":
            stages = ((("manual",), limit),)
        for kinds, budget in stages:
            for _ in range(budget):
                keys = ",".join("?" for _ in kinds)
                with connect(database) as db:
                    row = db.execute(
                        f"""SELECT url,kind,attempts FROM frontier WHERE source=? AND kind IN ({keys})
                            AND status='pending' AND next_at<=CURRENT_TIMESTAMP
                            ORDER BY CASE kind WHEN 'manual' THEN 0 WHEN 'history_seed' THEN 1
                            WHEN 'history' THEN 2 ELSE 3 END, attempts, rowid LIMIT 1""",
                        (domain, *kinds),
                    ).fetchone()
                if not row:
                    break
                url, kind, attempts = row
                try:
                    content, resolved = fetcher.fetch(url)
                    fetched += 1
                    is_article = kind in {"manual", "history_seed", "history", "article"}
                    article = extract_article(content, resolved, domain) if is_article else None
                    discovered = discovery(content, resolved, domain) if not is_article else []
                    with connect(database) as db:
                        if article and (mode != "backfill" or (article[4] or "").startswith("2026-")):
                            cur = db.execute(
                                """INSERT OR IGNORE INTO articles
                                   (url,source,title,body,published,image_url,image_caption,content_hash)
                                   VALUES (?,?,?,?,?,?,?,?)""", article)
                            saved += cur.rowcount
                        candidates = [(domain, normalized, "history" if mode == "backfill" and item_kind == "article" else item_kind)
                                      for item, item_kind, hint in discovered
                                      if (normalized := checked_url(urljoin(resolved, item), domain))
                                      and not (mode == "backfill" and hint and not hint.startswith("2026-"))]
                        db.executemany("INSERT OR IGNORE INTO frontier(source,url,kind) VALUES (?,?,?)", candidates)
                        recurring = kind in {"home", "feed", "sitemap"}
                        interval = "+30 minutes" if kind in {"home", "feed"} else "+24 hours"
                        status = "pending" if recurring else ("done" if article else "skipped")
                        db.execute("""UPDATE frontier SET status=?,next_at=datetime('now',?),attempts=0,error=NULL
                                     WHERE source=? AND url=?""", (status, interval, domain, url))
                except (requests.RequestException, OSError, EOFError, ValueError) as exc:
                    errors.append(str(exc)[:300])
                    blocked = isinstance(exc, PermissionError)
                    with connect(database) as db:
                        db.execute("""UPDATE frontier SET attempts=?,status=?,next_at=datetime('now',?),error=?
                                     WHERE source=? AND url=?""",
                                   (attempts+1, "blocked" if blocked else "pending",
                                    f"+{min(1440, 30 * 2 ** min(attempts, 6))} minutes",
                                    errors[-1], domain, url))
                    if isinstance(exc, requests.HTTPError) and exc.response.status_code in {429, 503}:
                        raise
    except (requests.RequestException, OSError, EOFError, ValueError) as exc:
        message = str(exc)[:300]
        if message not in errors:
            errors.append(message)
        with connect(database) as db:
            db.execute("""UPDATE frontier SET next_at=datetime('now','+30 minutes') WHERE source=?
                          AND status='pending' AND kind='manual' AND next_at<=CURRENT_TIMESTAMP""", (domain,))
    finally:
        if fetcher is not None:
            fetcher.session.close()
        error = "; ".join(errors[:3]) or None
        with connect(database) as db:
            db.execute("""UPDATE crawl_runs SET finished_at=CURRENT_TIMESTAMP,fetched=?,saved=?,error=? WHERE id=?""",
                       (fetched, saved, error, run_id))
            db.execute("UPDATE sources SET last_run=CURRENT_TIMESTAMP,last_error=? WHERE domain=?", (error,domain))
    return fetched, saved, error
