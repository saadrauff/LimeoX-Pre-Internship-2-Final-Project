import hashlib
import html
import json
import logging
import re
import threading

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import (
    urlparse, urlunparse, urljoin,
    parse_qsl, urlencode
)

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from bs4 import BeautifulSoup


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "Scraping" / "config.json"


def load_config():
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {CONFIG_PATH}"
        )

    with CONFIG_PATH.open("r", encoding="utf-8-sig") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError("config.json must contain a JSON object")

    return data


CONFIG = load_config()
SCRAPING_CONFIG = CONFIG.get("scraping", {})
FEATURES_CONFIG = CONFIG.get("features", {})
OUTPUT_CONFIG = CONFIG.get("output", {})


def project_path(value):
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


get_project_path = project_path


# ---------------------------------------------------------
# LOGGING
# ---------------------------------------------------------

log_path = project_path(
    OUTPUT_CONFIG.get("log", "Scraper_Data/scraper.log")
)
log_path.parent.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("NewsScraper")
logger.setLevel(logging.INFO)
logger.propagate = False

if not logger.handlers:
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )

    file_handler = logging.FileHandler(
        log_path,
        encoding="utf-8"
    )
    stream_handler = logging.StreamHandler()

    file_handler.setFormatter(formatter)
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)


# ---------------------------------------------------------
# HTTP CONFIGURATION
# ---------------------------------------------------------

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 Chrome/130.0.0.0 Safari/537.36"
)

HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": (
        "text/html,application/xhtml+xml,"
        "application/xml;q=0.9,*/*;q=0.8"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

REQUEST_TIMEOUT = SCRAPING_CONFIG.get(
    "request_timeout", [3, 8]
)

MAX_RETRIES = max(
    0,
    min(int(SCRAPING_CONFIG.get("max_retries", 2)), 5)
)

RETRY_BACKOFF = max(
    0.1,
    float(SCRAPING_CONFIG.get("retry_backoff", 1))
)

MAX_RESPONSE_SIZE = (
    max(
        1,
        int(SCRAPING_CONFIG.get("max_response_size_mb", 15))
    ) * 1024 * 1024
)


def get_request_timeout():
    value = REQUEST_TIMEOUT

    if isinstance(value, dict):
        connect = value.get("connect", 3)
        read = value.get("read", 8)
    elif isinstance(value, (list, tuple)):
        connect = value[0] if value else 3
        read = value[1] if len(value) > 1 else connect
    else:
        connect = read = value

    try:
        return (
            max(0.5, min(float(connect), 30)),
            max(0.5, min(float(read), 60))
        )
    except (TypeError, ValueError):
        return 3.0, 8.0


_thread_local = threading.local()


def get_session():
    session = getattr(_thread_local, "session", None)

    if session is not None:
        return session

    session = requests.Session()
    session.headers.update(HEADERS)

    retry = Retry(
        total=MAX_RETRIES,
        connect=MAX_RETRIES,
        read=0,
        status=MAX_RETRIES,
        backoff_factor=RETRY_BACKOFF,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=frozenset(["GET", "HEAD"]),
        respect_retry_after_header=True,
        raise_on_status=False,
    )

    adapter = HTTPAdapter(
        max_retries=retry,
        pool_connections=100,
        pool_maxsize=100,
    )

    session.mount("http://", adapter)
    session.mount("https://", adapter)

    _thread_local.session = session
    return session


def close_session():
    session = getattr(_thread_local, "session", None)

    if session is not None:
        session.close()
        del _thread_local.session


# ---------------------------------------------------------
# URL UTILITIES
# ---------------------------------------------------------

def normalize_url(raw_url, base_url=""):
    if not raw_url:
        return ""

    try:
        value = html.unescape(str(raw_url).strip())
        value = value.replace("\\/", "/")

        if base_url:
            value = urljoin(base_url, value)

        parsed = urlparse(value)

        if parsed.scheme.lower() not in ("http", "https"):
            return ""

        if not parsed.hostname:
            return ""

        query = [
            (key, val)
            for key, val in parse_qsl(
                parsed.query,
                keep_blank_values=True
            )
            if not key.lower().startswith("utm_")
            and key.lower() not in {
                "fbclid", "gclid", "mc_cid", "mc_eid"
            }
        ]

        return urlunparse((
            parsed.scheme.lower(),
            parsed.netloc.lower(),
            parsed.path or "/",
            "",
            urlencode(query, doseq=True),
            ""
        ))

    except (ValueError, TypeError):
        return ""


def get_domain(url):
    return urlparse(url).netloc.lower().removeprefix("www.")


def same_domain(url, domain):
    host = get_domain(url)
    domain = str(domain).lower().removeprefix("www.")
    return host == domain or host.endswith("." + domain)


# ---------------------------------------------------------
# TEXT UTILITIES
# ---------------------------------------------------------

def clean_text(value):
    if value is None:
        return ""

    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False)

    soup = BeautifulSoup(
        html.unescape(str(value)),
        "html.parser"
    )

    return re.sub(
        r"\s+", " ", soup.get_text(" ", strip=True)
    ).strip()


fast_text = clean_text


# ---------------------------------------------------------
# DATE UTILITIES
# ---------------------------------------------------------

def parse_datetime(value):
    if not value:
        return None

    try:
        value = str(value).strip()

        try:
            dt = datetime.fromisoformat(
                value.replace("Z", "+00:00")
            )
        except ValueError:
            try:
                dt = parsedate_to_datetime(value)
            except Exception:
                dt = datetime.strptime(
                    value[:10], "%Y-%m-%d"
                )

        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)

        return dt.astimezone(timezone.utc)

    except Exception:
        return None


def now_utc():
    return datetime.now(
        timezone.utc
    ).isoformat(timespec="seconds")


# ---------------------------------------------------------
# HASH UTILITIES
# ---------------------------------------------------------

def generate_url_hash(url):
    value = normalize_url(url)
    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


def generate_content_hash(content):
    value = clean_text(content).lower()
    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


# ---------------------------------------------------------
# JSON UTILITIES
# ---------------------------------------------------------

def save_json_atomic(filepath, data):
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    temporary = filepath.with_suffix(
        filepath.suffix + ".tmp"
    )

    try:
        with temporary.open("w", encoding="utf-8") as file:
            json.dump(
                data,
                file,
                indent=4,
                ensure_ascii=False,
                default=str
            )
            file.flush()

        temporary.replace(filepath)

    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def validate_config():
    required_sections = ("output", "features", "scraping")

    for section in required_sections:
        if section not in CONFIG:
            logger.warning(
                "Missing configuration section: %s",
                section
            )

    if int(CONFIG.get("target_articles", 0)) <= 0:
        raise ValueError("target_articles must be greater than zero")

    if not CONFIG.get("sources"):
        raise ValueError("No scraping sources configured")

    logger.info("Configuration loaded successfully.")
    logger.info("Target articles: %s", CONFIG["target_articles"])
    logger.info("Request timeout: %s", get_request_timeout())
    logger.info("Maximum HTTP retries: %s", MAX_RETRIES)


validate_config()