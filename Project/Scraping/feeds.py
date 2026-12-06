import threading
import time
import xml.etree.ElementTree as ET

from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser
from concurrent.futures import ThreadPoolExecutor, as_completed

from utils import (
    CONFIG,
    SCRAPING_CONFIG,
    FEATURES_CONFIG,
    get_session,
    get_request_timeout,
    normalize_url,
    get_domain,
    MAX_RESPONSE_SIZE,
    logger
)


FEED_CONFIG = CONFIG.get("feeds", {})

ROBOTS_ENABLED = FEATURES_CONFIG.get(
    "robots_txt_respect", True
)

RSS_ENABLED = FEATURES_CONFIG.get("rss_enabled", True)
SITEMAP_ENABLED = FEATURES_CONFIG.get("sitemap_enabled", True)

MAX_SITEMAPS = max(
    1,
    int(SCRAPING_CONFIG.get("max_sitemaps_per_source", 20))
)

MAX_URLS_PER_SOURCE = max(
    1,
    int(SCRAPING_CONFIG.get("max_urls_per_source", 25000))
)

MAX_TOTAL_CANDIDATES = max(
    1,
    int(SCRAPING_CONFIG.get("max_total_candidates", 1000000))
)

DISCOVERY_WORKERS = max(
    1,
    min(int(SCRAPING_CONFIG.get("discovery_workers", 16)), 32)
)

ROBOTS_CACHE = {}
ROBOTS_LOCK = threading.RLock()


def fetch_text(url, timeout=None):
    session = get_session()

    try:
        response = session.get(
            url,
            timeout=timeout or get_request_timeout(),
            stream=True
        )
        response.raise_for_status()

        chunks = []
        total = 0

        for chunk in response.iter_content(chunk_size=65536):
            if not chunk:
                continue

            total += len(chunk)

            if total > MAX_RESPONSE_SIZE:
                raise ValueError("Response exceeds configured size limit")

            chunks.append(chunk)

        encoding = response.encoding or "utf-8"
        return b"".join(chunks).decode(
            encoding, errors="replace"
        )

    finally:
        try:
            response.close()
        except Exception:
            pass


def get_robots_parser(url):
    parsed = urlparse(url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    domain = get_domain(url)

    with ROBOTS_LOCK:
        cached = ROBOTS_CACHE.get(domain)

        if cached and time.time() - cached["time"] < 3600:
            return cached["parser"]

    parser = RobotFileParser()
    parser.set_url(robots_url)

    try:
        text = fetch_text(robots_url)

        parser.parse(text.splitlines())

    except Exception as exc:
        # If robots.txt cannot be retrieved, do not assume permission.
        logger.warning(
            "Could not retrieve robots.txt | %s | %s",
            robots_url,
            exc
        )
        parser.parse(["User-agent: *", "Disallow: /"])

    with ROBOTS_LOCK:
        ROBOTS_CACHE[domain] = {
            "time": time.time(),
            "parser": parser
        }

    return parser


def robots_allowed(url):
    if not ROBOTS_ENABLED:
        return True

    try:
        parser = get_robots_parser(url)
        return parser.can_fetch("*", url)
    except Exception as exc:
        logger.warning("Robots check failed | %s | %s", url, exc)
        return False


def is_article_url(url):
    if not url:
        return False

    parsed = urlparse(url)
    path = parsed.path.lower()

    if not path or path == "/":
        return False

    excluded_extensions = (
        ".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg",
        ".pdf", ".zip", ".rar", ".mp4", ".mp3", ".css",
        ".js", ".xml", ".json", ".ico", ".woff", ".woff2"
    )

    if path.endswith(excluded_extensions):
        return False

    excluded_paths = (
        "/tag/", "/tags/", "/category/", "/categories/",
        "/author/", "/authors/", "/search", "/page/",
        "/login", "/register", "/subscribe", "/privacy",
        "/terms", "/contact", "/about", "/advertise",
        "/newsletter", "/account", "/cart"
    )

    if any(part in path for part in excluded_paths):
        return False

    return True


def parse_xml(xml_text):
    try:
        return ET.fromstring(xml_text)
    except ET.ParseError:
        return None


def local_name(tag):
    return tag.rsplit("}", 1)[-1].lower()


def discover_rss_urls(source):
    if not RSS_ENABLED:
        return []

    homepage = source["url"]
    candidates = [
        urljoin(homepage, "/feed/"),
        urljoin(homepage, "/feed"),
        urljoin(homepage, "/rss"),
        urljoin(homepage, "/rss.xml"),
        urljoin(homepage, "/feed.xml"),
        urljoin(homepage, "/atom.xml"),
    ]

    try:
        from bs4 import BeautifulSoup

        html_text = fetch_text(homepage)
        soup = BeautifulSoup(html_text, "html.parser")

        for tag in soup.find_all("link", href=True):
            rel = tag.get("rel", [])
            rel_text = " ".join(rel).lower() if isinstance(rel, list) else str(rel).lower()
            content_type = str(tag.get("type", "")).lower()

            if "alternate" in rel_text and (
                "rss" in content_type
                or "atom" in content_type
                or "xml" in content_type
            ):
                candidates.append(
                    urljoin(homepage, tag["href"])
                )

    except Exception as exc:
        logger.debug(
            "RSS autodiscovery failed | %s | %s",
            homepage,
            exc
        )

    result = []
    seen = set()

    for candidate in candidates:
        normalized = normalize_url(candidate)

        if normalized and normalized not in seen:
            seen.add(normalized)
            result.append(normalized)

    return result


def parse_feed(feed_url, source_name):
    urls = []

    try:
        xml_text = fetch_text(feed_url)
        root = parse_xml(xml_text)

        if root is None:
            return urls

        for element in root.iter():
            name = local_name(element.tag)

            if name == "item":
                link = None

                for child in element:
                    if local_name(child.tag) == "link":
                        link = child.text
                        break

                if link:
                    normalized = normalize_url(link, feed_url)

                    if normalized and is_article_url(normalized):
                        urls.append({
                            "url": normalized,
                            "source": source_name
                        })

            elif name == "entry":
                for child in element:
                    if local_name(child.tag) == "link":
                        href = child.attrib.get("href")

                        if href:
                            normalized = normalize_url(href, feed_url)

                            if normalized and is_article_url(normalized):
                                urls.append({
                                    "url": normalized,
                                    "source": source_name
                                })
                                break

    except Exception as exc:
        logger.debug(
            "Feed parsing failed | %s | %s",
            feed_url,
            exc
        )

    return urls


def discover_sitemaps(source):
    if not SITEMAP_ENABLED:
        return []

    homepage = source["url"]
    sitemap_urls = []

    try:
        parser = get_robots_parser(homepage)

        for sitemap in parser.site_maps() or []:
            normalized = normalize_url(sitemap)

            if normalized:
                sitemap_urls.append(normalized)

    except Exception:
        pass

    parsed = urlparse(homepage)
    base = f"{parsed.scheme}://{parsed.netloc}"

    sitemap_urls.extend([
        urljoin(base, "/sitemap.xml"),
        urljoin(base, "/sitemap_index.xml"),
        urljoin(base, "/sitemap-index.xml"),
        urljoin(base, "/news-sitemap.xml"),
        urljoin(base, "/sitemap-news.xml")
    ])

    unique = []
    seen = set()

    for url in sitemap_urls:
        normalized = normalize_url(url)

        if normalized and normalized not in seen:
            seen.add(normalized)
            unique.append(normalized)

    return unique[:MAX_SITEMAPS]


def parse_sitemap(sitemap_url, source_name, depth=0, seen=None):
    if seen is None:
        seen = set()

    if depth > 2 or sitemap_url in seen:
        return []

    seen.add(sitemap_url)
    results = []

    try:
        xml_text = fetch_text(sitemap_url)
        root = parse_xml(xml_text)

        if root is None:
            return results

        root_name = local_name(root.tag)

        if root_name == "sitemapindex":
            nested = []

            for element in root:
                if local_name(element.tag) != "sitemap":
                    continue

                for child in element:
                    if local_name(child.tag) == "loc" and child.text:
                        nested.append(
                            normalize_url(child.text.strip())
                        )
                        break

            for nested_url in nested[:MAX_SITEMAPS]:
                if nested_url:
                    results.extend(
                        parse_sitemap(
                            nested_url,
                            source_name,
                            depth + 1,
                            seen
                        )
                    )

                    if len(results) >= MAX_URLS_PER_SOURCE:
                        break

        elif root_name == "urlset":
            for element in root:
                if local_name(element.tag) != "url":
                    continue

                for child in element:
                    if local_name(child.tag) == "loc" and child.text:
                        url = normalize_url(
                            child.text.strip()
                        )

                        if url and is_article_url(url):
                            results.append({
                                "url": url,
                                "source": source_name
                            })

                        break

                if len(results) >= MAX_URLS_PER_SOURCE:
                    break

    except Exception as exc:
        logger.debug(
            "Sitemap parsing failed | %s | %s",
            sitemap_url,
            exc
        )

    return results


def discover_homepage_links(source):
    homepage = source["url"]
    source_name = source["name"]
    results = []

    try:
        from bs4 import BeautifulSoup

        html_text = fetch_text(homepage)
        soup = BeautifulSoup(html_text, "html.parser")

        for tag in soup.find_all("a", href=True):
            url = normalize_url(tag["href"], homepage)

            if not url or not is_article_url(url):
                continue

            if not urlparse(url).netloc:
                continue

            results.append({
                "url": url,
                "source": source_name
            })

            if len(results) >= MAX_URLS_PER_SOURCE:
                break

    except Exception as exc:
        logger.warning(
            "Homepage link discovery failed | %s | %s",
            homepage,
            exc
        )

    return results


def discover_source(source):
    source_name = source["name"]
    logger.info(
        "Discovery started | %s | %s",
        source_name,
        source["url"]
    )

    collected = []
    seen = set()

    def add_items(items):
        for item in items:
            url = item.get("url")

            if not url or url in seen:
                continue

            seen.add(url)
            collected.append(item)

            if len(collected) >= MAX_URLS_PER_SOURCE:
                break

    if RSS_ENABLED:
        feed_urls = discover_rss_urls(source)

        for feed_url in feed_urls:
            add_items(parse_feed(feed_url, source_name))

            if len(collected) >= MAX_URLS_PER_SOURCE:
                break

    if SITEMAP_ENABLED and len(collected) < MAX_URLS_PER_SOURCE:
        for sitemap_url in discover_sitemaps(source):
            remaining = MAX_URLS_PER_SOURCE - len(collected)

            if remaining <= 0:
                break

            add_items(
                parse_sitemap(sitemap_url, source_name)[:remaining]
            )

    if len(collected) < MAX_URLS_PER_SOURCE:
        add_items(discover_homepage_links(source))

    logger.info(
        "Discovery completed | %s | URLs: %s",
        source_name,
        len(collected)
    )

    return collected[:MAX_URLS_PER_SOURCE]


def discover_all_sources():
    sources = CONFIG.get("sources", [])
    all_results = []
    seen = set()

    logger.info(
        "Starting discovery for %s sources",
        len(sources)
    )

    with ThreadPoolExecutor(
        max_workers=DISCOVERY_WORKERS,
        thread_name_prefix="discovery"
    ) as executor:

        futures = {
            executor.submit(discover_source, source): source
            for source in sources
        }

        for future in as_completed(futures):
            source = futures[future]

            try:
                items = future.result()

                for item in items:
                    url = item["url"]

                    if url in seen:
                        continue

                    seen.add(url)
                    all_results.append(item)

                    if len(all_results) >= MAX_TOTAL_CANDIDATES:
                        break

            except Exception:
                logger.exception(
                    "Source discovery failed | %s",
                    source.get("name", "Unknown")
                )

            if len(all_results) >= MAX_TOTAL_CANDIDATES:
                logger.warning(
                    "Maximum candidate URL limit reached."
                )
                break

    logger.info(
        "Discovery finished | Unique URLs: %s",
        len(all_results)
    )

    return all_results[:MAX_TOTAL_CANDIDATES]