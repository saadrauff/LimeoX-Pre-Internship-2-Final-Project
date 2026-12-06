
import hashlib
import html
import re

from datetime import datetime
from html.parser import HTMLParser
from urllib.parse import (
    urlsplit,
    urlunsplit,
    parse_qsl,
    urlencode
)


EXPECTED_COLUMNS = [
    "article_id",
    "title",
    "url",
    "source",
    "author",
    "description",
    "content",
    "published_datetime",
    "published_date",
    "published_time",
    "image_url",
    "language",
    "scraped_at",
    "content_hash"
]


WHITESPACE_RE = re.compile(r"\s+")

CONTROL_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]"
)

SCRIPT_STYLE_RE = re.compile(
    r"(?is)<(script|style|noscript|svg|iframe|form|header|footer|nav|aside)\b.*?</\1\s*>"
)

TAG_RE = re.compile(r"(?s)<[^>]+>")

URL_TRACKING_KEYS = {
    "fbclid",
    "gclid",
    "mc_cid",
    "mc_eid",
    "ref",
    "ref_src"
}


class _TextExtractor(HTMLParser):

    """Extract visible text while ignoring non-content HTML elements."""

    SKIP_TAGS = {
        "script",
        "style",
        "noscript",
        "svg",
        "iframe",
        "form",
        "header",
        "footer",
        "nav",
        "aside"
    }

    def __init__(self):

        super().__init__(convert_charrefs=True)

        self.parts = []
        self.skip_depth = 0

    def handle_starttag(self, tag, attrs):

        if tag.lower() in self.SKIP_TAGS:

            self.skip_depth += 1

        elif self.skip_depth == 0 and tag.lower() in {
            "p",
            "div",
            "br",
            "li",
            "article",
            "section",
            "h1",
            "h2",
            "h3",
            "h4",
            "tr"
        }:

            self.parts.append(" ")

    def handle_endtag(self, tag):

        if (
            tag.lower() in self.SKIP_TAGS
            and self.skip_depth
        ):

            self.skip_depth -= 1

        elif self.skip_depth == 0 and tag.lower() in {
            "p",
            "div",
            "li",
            "article",
            "section",
            "h1",
            "h2",
            "h3",
            "h4",
            "tr"
        }:

            self.parts.append(" ")

    def handle_data(self, data):

        if self.skip_depth == 0 and data:

            self.parts.append(data)

    def text(self):

        return " ".join(self.parts)


def clean_text(value):

    """Decode HTML entities and normalize visible text."""

    if value is None:
        return ""

    value = str(value)

    if not value.strip():
        return ""

    value = html.unescape(value)

    parser = _TextExtractor()

    try:

        parser.feed(value)
        parser.close()

        value = parser.text()

    except Exception:

        value = SCRIPT_STYLE_RE.sub(" ", value)

        value = TAG_RE.sub(" ", value)

    value = CONTROL_RE.sub(" ", value)

    value = value.replace("\u200b", "")
    value = value.replace("\ufeff", "")

    value = WHITESPACE_RE.sub(
        " ",
        value
    ).strip()

    return value


def normalize_url(value, remove_tracking=True):

    """Normalize HTTP and HTTPS URLs."""

    if value is None:
        return ""

    raw = str(value).strip()

    if not raw:
        return ""

    try:

        parts = urlsplit(raw)

        scheme = parts.scheme.lower()

        if scheme not in {"http", "https"}:
            return ""

        if not parts.netloc:
            return ""

        hostname = (
            parts.hostname or ""
        ).lower()

        if not hostname:
            return ""

        if any(ch.isspace() for ch in hostname):
            return ""

        try:
            port = parts.port

        except ValueError:
            return ""

        netloc = hostname

        if port and not (
            (scheme == "http" and port == 80)
            or
            (scheme == "https" and port == 443)
        ):

            netloc = f"{hostname}:{port}"

        path = re.sub(
            r"/{2,}",
            "/",
            parts.path or "/"
        )

        if path != "/":
            path = path.rstrip("/")

        query = parts.query

        if remove_tracking and query:

            pairs = [
                (key, value)
                for key, value in parse_qsl(
                    query,
                    keep_blank_values=True
                )
                if key.lower() not in URL_TRACKING_KEYS
                and not key.lower().startswith("utm_")
            ]

            query = urlencode(
                pairs,
                doseq=True
            )

        return urlunsplit(
            (
                scheme,
                netloc,
                path,
                query,
                ""
            )
        )

    except Exception:

        return ""


def normalize_datetime(value):

    """Convert recognizable dates into ISO 8601 format."""

    if value is None:
        return ""

    raw = str(value).strip()

    if not raw:
        return ""

    candidates = [raw]

    if raw.endswith("Z"):

        candidates.append(
            raw[:-1] + "+00:00"
        )

    formats = [

        "%Y-%m-%d %H:%M:%S",

        "%Y-%m-%d %H:%M",

        "%Y-%m-%d",

        "%Y/%m/%d %H:%M:%S",

        "%Y/%m/%d %H:%M",

        "%Y/%m/%d",

        "%d-%m-%Y %H:%M:%S",

        "%d-%m-%Y",

        "%B %d, %Y",

        "%b %d, %Y"
    ]

    for candidate in candidates:

        try:

            parsed = datetime.fromisoformat(
                candidate
            )

            return parsed.isoformat()

        except ValueError:
            pass

    for fmt in formats:

        try:

            parsed = datetime.strptime(
                raw,
                fmt
            )

            return parsed.isoformat()

        except ValueError:
            pass

    return ""


def create_hash(value):

    """Generate SHA-256 hash from normalized article content."""

    normalized = clean_text(
        value
    ).lower()

    if not normalized:
        return ""

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


def article_fingerprint(article):

    """Generate fallback duplicate fingerprint."""

    title = clean_text(
        article.get("title", "")
    ).lower()

    content = clean_text(
        article.get("content", "")
    ).lower()

    source = clean_text(
        article.get("source", "")
    ).lower()

    basis = (
        f"{title}|{source}|{content[:1200]}"
    )

    if not title and not content:
        return ""

    return hashlib.sha256(
        basis.encode("utf-8")
    ).hexdigest()


def normalize_article(row, config):

    """Normalize article fields without adding output columns."""

    article = {
        column: ""
        for column in EXPECTED_COLUMNS
    }

    for column in EXPECTED_COLUMNS:

        value = row.get(
            column,
            ""
        )

        article[column] = (
            ""
            if value is None
            else str(value).strip()
        )

    text_fields = [

        "article_id",
        "title",
        "source",
        "author",
        "description",
        "content",
        "language"

    ]

    for field in text_fields:

        article[field] = clean_text(
            article[field]
        )

    article["url"] = normalize_url(
        article["url"]
    )

    article["image_url"] = normalize_url(
        article["image_url"]
    )

    article["published_datetime"] = normalize_datetime(
        article["published_datetime"]
    )

    article["scraped_at"] = normalize_datetime(
        article["scraped_at"]
    )

    # Derive date and time from publication timestamp
    # only when the corresponding fields are missing.

    if article["published_datetime"]:

        try:

            parsed = datetime.fromisoformat(
                article["published_datetime"]
            )

            if not article["published_date"]:

                article["published_date"] = (
                    parsed.date().isoformat()
                )

            if not article["published_time"]:

                article["published_time"] = (
                    parsed.time()
                    .replace(microsecond=0)
                    .isoformat()
                )

        except ValueError:
            pass

    article["published_date"] = clean_text(
        article["published_date"]
    )

    article["published_time"] = clean_text(
        article["published_time"]
    )

    # Generate content hash if missing.

    if not article["content_hash"]:

        article["content_hash"] = create_hash(
            article["content"]
        )

    else:

        article["content_hash"] = (
            article["content_hash"].strip().lower()
        )

    # Generate article ID if missing.

    if not article["article_id"]:

        seed = (
            article["url"]
            or article_fingerprint(article)
        )

        article["article_id"] = (
            hashlib.sha256(
                seed.encode("utf-8")
            ).hexdigest()[:20]
            if seed
            else ""
        )

    return article


def validate_article(article, config):

    """Validate required article fields and return reasons."""

    reasons = []

    required = config.get(
        "required_fields",
        ["title", "url", "content"]
    )

    for field in required:

        if not article.get(field, "").strip():

            reasons.append(
                f"missing_{field}"
            )

    min_title = int(
        config.get("min_title_chars", 5)
    )

    min_content = int(
        config.get("min_content_chars", 100)
    )

    if len(article.get("title", "")) < min_title:

        reasons.append(
            "title_too_short"
        )

    if len(article.get("content", "")) < min_content:

        reasons.append(
            "content_too_short"
        )

    if (
        article.get("url")
        and not normalize_url(article["url"])
    ):

        reasons.append(
            "invalid_url"
        )

    status = (

        article.get("status")
        or article.get("scrape_status")
        or article.get("request_status")
        or ""

    ).strip().lower()

    failed_values = {

        str(value).lower()

        for value in config.get(
            "failed_status_values",
            ["failed", "error", "timeout", "blocked"]
        )

    }

    if status in failed_values:

        reasons.append(
            "failed_scrape_result"
        )

    return not reasons, reasons


def setup_logger(log_level="INFO"):

    """Configure console logging without creating extra files."""

    import logging

    logger = logging.getLogger(
        "data_clean"
    )

    logger.handlers.clear()

    logger.setLevel(
        getattr(
            logging,
            str(log_level).upper(),
            logging.INFO
        )
    )

    handler = logging.StreamHandler()

    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s"
        )
    )

    logger.addHandler(handler)

    logger.propagate = False

    return logger
