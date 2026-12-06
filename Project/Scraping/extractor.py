import json
import re

from bs4 import BeautifulSoup
from urllib.parse import urljoin

from utils import (
    SCRAPING_CONFIG,
    clean_text,
    normalize_url,
    parse_datetime,
    now_utc,
    generate_url_hash,
    generate_content_hash,
    logger
)


MIN_CONTENT = max(
    1,
    int(SCRAPING_CONFIG.get("minimum_content_characters", 300))
)

MAX_CONTENT = max(
    MIN_CONTENT,
    int(SCRAPING_CONFIG.get("maximum_content_characters", 20000))
)


def get_meta(soup, *names):
    for name in names:
        tag = soup.find(
            "meta",
            attrs={"property": name}
        ) or soup.find(
            "meta",
            attrs={"name": name}
        )

        if tag and tag.get("content"):
            value = clean_text(tag["content"])

            if value:
                return value

    return ""


def parse_json_ld(soup):
    objects = []

    for script in soup.find_all(
        "script",
        type="application/ld+json"
    ):
        raw = script.string or script.get_text()

        if not raw:
            continue

        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            continue

        if isinstance(data, list):
            objects.extend(data)
        elif isinstance(data, dict):
            graph = data.get("@graph")

            if isinstance(graph, list):
                objects.extend(graph)

            objects.append(data)

    return objects


def flatten_json_ld(objects):
    for item in objects:
        if not isinstance(item, dict):
            continue

        item_type = item.get("@type", "")

        if isinstance(item_type, list):
            types = [str(value).lower() for value in item_type]
        else:
            types = [str(item_type).lower()]

        if any(
            value in types
            for value in (
                "article",
                "newsarticle",
                "reportagenewsarticle",
                "blogposting",
                "techarticle"
            )
        ):
            return item

    return objects[0] if objects else {}


def extract_author(value):
    if isinstance(value, list):
        names = [
            extract_author(item)
            for item in value
        ]
        return ", ".join(name for name in names if name)

    if isinstance(value, dict):
        return clean_text(
            value.get("name")
            or value.get("alternateName")
            or ""
        )

    return clean_text(value)


def extract_image(value, page_url):
    if isinstance(value, list):
        value = value[0] if value else ""

    if isinstance(value, dict):
        value = value.get("url") or value.get("contentUrl") or ""

    if not value:
        return ""

    return normalize_url(str(value), page_url)


def extract_content(soup):
    for element in soup.select(
        "script, style, nav, footer, header, aside, "
        "form, noscript, iframe, button, .advertisement, "
        ".related-articles, .social-share"
    ):
        element.decompose()

    selectors = [
        "article",
        "[itemprop='articleBody']",
        ".article-body",
        ".article-content",
        ".post-content",
        ".entry-content",
        ".story-body",
        ".content-body",
        "main"
    ]

    candidates = []

    for selector in selectors:
        for element in soup.select(selector):
            text = clean_text(element.get_text(" ", strip=True))

            if len(text) > len(" ".join(candidates)):
                candidates = [text]

    if candidates:
        content = candidates[0]
    else:
        paragraphs = [
            clean_text(p.get_text(" ", strip=True))
            for p in soup.find_all("p")
        ]

        content = " ".join(
            paragraph
            for paragraph in paragraphs
            if len(paragraph) > 40
        )

    content = re.sub(r"\s+", " ", content).strip()
    return content[:MAX_CONTENT]


def extract_article(page_html, url, source):
    if not page_html or not url:
        return None

    try:
        soup = BeautifulSoup(page_html, "html.parser")

        json_ld_objects = parse_json_ld(soup)
        structured = flatten_json_ld(json_ld_objects)

        # TITLE
        title = (
            clean_text(structured.get("headline"))
            or get_meta(
                soup,
                "og:title",
                "twitter:title"
            )
        )

        if not title and soup.title:
            title = clean_text(soup.title.get_text())

        if not title:
            heading = soup.find("h1")
            title = clean_text(heading.get_text()) if heading else ""

        # AUTHOR
        author = (
            extract_author(structured.get("author"))
            or get_meta(
                soup,
                "author",
                "article:author",
                "parsely-author"
            )
        )

        # DESCRIPTION
        description = (
            clean_text(structured.get("description"))
            or get_meta(
                soup,
                "description",
                "og:description",
                "twitter:description"
            )
        )

        # PUBLISHED DATE
        published_value = (
            structured.get("datePublished")
            or structured.get("dateCreated")
            or get_meta(
                soup,
                "article:published_time",
                "datePublished",
                "pubdate",
                "publishdate",
                "date"
            )
        )

        published_dt = parse_datetime(published_value)

        published_datetime = (
            published_dt.isoformat(timespec="seconds")
            if published_dt else ""
        )

        published_date = (
            published_dt.date().isoformat()
            if published_dt else ""
        )

        published_time = (
            published_dt.time().replace(
                tzinfo=None
            ).isoformat(timespec="seconds")
            if published_dt else ""
        )

        # IMAGE
        image_url = (
            extract_image(structured.get("image"), url)
            or normalize_url(
                get_meta(soup, "og:image", "twitter:image"),
                url
            )
        )

        # CONTENT
        content = extract_content(soup)

        if not title or len(content) < MIN_CONTENT:
            return None

        # LANGUAGE
        language = ""

        html_tag = soup.find("html")

        if html_tag:
            language = clean_text(
                html_tag.get("lang", "")
            )

        if not language:
            language = get_meta(soup, "og:locale")

        normalized_url = normalize_url(url)

        if not normalized_url:
            return None

        content_hash = generate_content_hash(content)

        article = {
            "article_id": generate_url_hash(normalized_url),
            "title": title[:1000],
            "url": normalized_url,
            "source": source or "Unknown",
            "author": author[:500],
            "description": description[:3000],
            "content": content,
            "published_datetime": published_datetime,
            "published_date": published_date,
            "published_time": published_time,
            "image_url": image_url,
            "language": language[:50],
            "scraped_at": now_utc(),
            "content_hash": content_hash
        }

        return article

    except Exception:
        logger.exception(
            "Article extraction error | %s",
            url
        )
        return None