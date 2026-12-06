import threading
import time

from concurrent.futures import ThreadPoolExecutor, as_completed
from requests.exceptions import (
    Timeout,
    ConnectionError,
    RequestException
)

from utils import (
    CONFIG,
    SCRAPING_CONFIG,
    FEATURES_CONFIG,
    get_session,
    close_session,
    get_request_timeout,
    normalize_url,
    get_domain,
    MAX_RESPONSE_SIZE,
    logger
)

from feeds import robots_allowed
from extractor import extract_article


WORKERS = max(
    1,
    min(int(SCRAPING_CONFIG.get("workers", 100)), 200)
)

BATCH_SIZE = max(
    1,
    int(SCRAPING_CONFIG.get("batch_size", 500))
)

REQUEST_DELAY = max(
    0.0,
    float(SCRAPING_CONFIG.get("request_delay_seconds", 0.5))
)

MIN_CONTENT = max(
    1,
    int(SCRAPING_CONFIG.get("minimum_content_characters", 300))
)

MAX_WORKERS_PER_DOMAIN = max(
    1,
    int(SCRAPING_CONFIG.get("max_workers_per_domain", 5))
)

TARGET_ARTICLES = max(
    1,
    int(CONFIG.get("target_articles", 110000))
)


class RequestScraper:

    def __init__(self, database):
        self.db = database

        self.target = TARGET_ARTICLES
        self.saved_count = database.article_count()

        self.stop_event = threading.Event()
        self.lock = threading.RLock()

        self.domain_semaphores = {}
        self.domain_next_time = {}
        self.domain_registry_lock = threading.Lock()

        self.stats = {
            "processed": 0,
            "saved": 0,
            "duplicates": 0,
            "failed": 0,
            "skipped": 0,
            "selenium_candidates": 0,
            "robots_blocked": 0
        }

        self.checkpoint_every = max(
            1,
            int(SCRAPING_CONFIG.get("checkpoint_every", 100))
        )

        self.processed_since_checkpoint = 0

    # -----------------------------------------------------
    # DOMAIN CONCURRENCY AND RATE LIMITING
    # -----------------------------------------------------

    def get_domain_semaphore(self, domain):
        with self.domain_registry_lock:
            if domain not in self.domain_semaphores:
                self.domain_semaphores[domain] = (
                    threading.BoundedSemaphore(
                        MAX_WORKERS_PER_DOMAIN
                    )
                )

            return self.domain_semaphores[domain]

    def enforce_domain_delay(self, url):
        domain = get_domain(url)

        with self.domain_registry_lock:
            now = time.monotonic()

            next_time = self.domain_next_time.get(
                domain, 0.0
            )

            delay = max(0.0, next_time - now)

            self.domain_next_time[domain] = (
                max(now, next_time) + REQUEST_DELAY
            )

        return not self.stop_event.wait(delay)

    # -----------------------------------------------------
    # HTTP REQUEST
    # -----------------------------------------------------

    def fetch_page(self, url):
        session = get_session()

        response = session.get(
            url,
            timeout=get_request_timeout(),
            stream=True,
            allow_redirects=True
        )

        try:
            response.raise_for_status()

            content_type = response.headers.get(
                "Content-Type", ""
            ).lower()

            if content_type and not any(
                value in content_type
                for value in (
                    "text/html",
                    "application/xhtml+xml"
                )
            ):
                raise ValueError(
                    f"Unsupported content type: {content_type}"
                )

            chunks = []
            total_size = 0

            for chunk in response.iter_content(
                chunk_size=65536
            ):
                if self.stop_event.is_set():
                    raise InterruptedError(
                        "Scraper stop requested"
                    )

                if not chunk:
                    continue

                total_size += len(chunk)

                if total_size > MAX_RESPONSE_SIZE:
                    raise ValueError(
                        "Response exceeded maximum configured size"
                    )

                chunks.append(chunk)

            encoding = response.encoding or "utf-8"

            page_html = b"".join(chunks).decode(
                encoding,
                errors="replace"
            )

            final_url = normalize_url(
                response.url or url
            )

            return page_html, final_url

        finally:
            response.close()

    # -----------------------------------------------------
    # SINGLE URL
    # -----------------------------------------------------

    def scrape_one(self, item):
        url = item.get("url")
        source = item.get("source", "Unknown")

        if not url or self.stop_event.is_set():
            return

        if not self.db.mark_processing(url):
            return

        domain = get_domain(url)
        semaphore = self.get_domain_semaphore(domain)
        acquired = False

        try:
            if FEATURES_CONFIG.get(
                "robots_txt_respect", True
            ):
                if not robots_allowed(url):
                    self.db.mark_skipped(
                        url,
                        "Blocked by robots.txt"
                    )

                    with self.lock:
                        self.stats["robots_blocked"] += 1

                    return

            acquired = semaphore.acquire(
                timeout=30
            )

            if not acquired:
                raise TimeoutError(
                    "Domain concurrency wait expired"
                )

            if not self.enforce_domain_delay(url):
                raise InterruptedError(
                    "Scraper stopped before request"
                )

            page_html, final_url = self.fetch_page(url)

            if self.stop_event.is_set():
                return

            article = extract_article(
                page_html,
                final_url or url,
                source
            )

            if not article:
                if FEATURES_CONFIG.get(
                    "selenium_fallback_enabled", True
                ):
                    self.db.mark_dynamic_candidate(
                        url,
                        "Article content not extractable from static HTML"
                    )

                    with self.lock:
                        self.stats["selenium_candidates"] += 1

                else:
                    self.db.mark_failed(
                        url,
                        "Article extraction failed"
                    )

                    with self.lock:
                        self.stats["failed"] += 1

                return

            content = article.get("content", "")

            if len(content.strip()) < MIN_CONTENT:
                if FEATURES_CONFIG.get(
                    "selenium_fallback_enabled", True
                ):
                    self.db.mark_dynamic_candidate(
                        url,
                        "Static page content below minimum length"
                    )

                    with self.lock:
                        self.stats["selenium_candidates"] += 1

                else:
                    self.db.mark_failed(
                        url,
                        "Content below minimum length"
                    )

                    with self.lock:
                        self.stats["failed"] += 1

                return

            # Keep the originally discovered URL as the queue key.
            # The final redirected URL remains available to the extractor,
            # but the database URL must match the queue record.
            article["url"] = url

            result = self.db.save_article(article)

            with self.lock:
                if result == "saved":
                    self.saved_count += 1
                    self.stats["saved"] += 1

                elif result == "duplicate":
                    self.stats["duplicates"] += 1

                else:
                    self.db.mark_failed(
                        url,
                        f"Database rejected article: {result}"
                    )
                    self.stats["failed"] += 1
                    return

                current = self.saved_count

            logger.info(
                "Requests %s | %s | %s/%s",
                result,
                article.get("title", "")[:75],
                current,
                self.target
            )

        except (Timeout, ConnectionError) as exc:
            self.db.mark_failed(url, str(exc))

            with self.lock:
                self.stats["failed"] += 1

            logger.warning(
                "Request connection/timeout error | %s | %s",
                url,
                exc
            )

        except RequestException as exc:
            self.db.mark_failed(url, str(exc))

            with self.lock:
                self.stats["failed"] += 1

            logger.warning(
                "HTTP request failed | %s | %s",
                url,
                exc
            )

        except InterruptedError as exc:
            self.db.mark_failed(url, str(exc))

        except Exception as exc:
            self.db.mark_failed(url, str(exc))

            with self.lock:
                self.stats["failed"] += 1

            logger.warning(
                "Requests scraper failed | %s | %s",
                url,
                exc
            )

        finally:
            if acquired:
                semaphore.release()

            with self.lock:
                self.stats["processed"] += 1
                self.processed_since_checkpoint += 1

                if (
                    self.processed_since_checkpoint
                    >= self.checkpoint_every
                ):
                    self.processed_since_checkpoint = 0
                    logger.info(
                        "Requests checkpoint | Articles: %s/%s | Stats: %s",
                        self.saved_count,
                        self.target,
                        dict(self.stats)
                    )

            close_session()

    # -----------------------------------------------------
    # MAIN ENGINE
    # -----------------------------------------------------

    def run(self):
        if not FEATURES_CONFIG.get("requests_enabled", True):
            logger.info("Requests scraper disabled.")
            return

        logger.info("=" * 65)
        logger.info("REQUESTS SCRAPER STARTED")
        logger.info("Existing articles: %s", self.saved_count)
        logger.info("Target articles: %s", self.target)
        logger.info("Workers: %s", WORKERS)
        logger.info("Batch size: %s", BATCH_SIZE)
        logger.info(
            "Max workers per domain: %s",
            MAX_WORKERS_PER_DOMAIN
        )
        logger.info("=" * 65)

        with ThreadPoolExecutor(
            max_workers=WORKERS,
            thread_name_prefix="request-worker"
        ) as executor:

            while not self.stop_event.is_set():
                with self.lock:
                    remaining = self.target - self.saved_count

                if remaining <= 0:
                    logger.info(
                        "Target article count reached."
                    )
                    break

                items = self.db.get_pending(
                    min(BATCH_SIZE, remaining)
                )

                if not items:
                    logger.info(
                        "No more Requests-pending URLs."
                    )
                    break

                futures = [
                    executor.submit(
                        self.scrape_one,
                        item
                    )
                    for item in items
                ]

                for future in as_completed(futures):
                    try:
                        future.result()
                    except Exception:
                        logger.exception(
                            "Unexpected Requests worker error"
                        )

                    if self.stop_event.is_set():
                        break

                logger.info(
                    "Requests progress | %s/%s | %s",
                    self.saved_count,
                    self.target,
                    dict(self.stats)
                )

        logger.info("=" * 65)
        logger.info("REQUESTS SCRAPER FINISHED")
        logger.info(
            "Articles saved: %s/%s",
            self.saved_count,
            self.target
        )
        logger.info("Statistics: %s", self.stats)
        logger.info("=" * 65)

    def stop(self):
        self.stop_event.set()
        logger.warning("Requests stop requested.")