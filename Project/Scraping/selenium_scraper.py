import threading
import time

from concurrent.futures import ThreadPoolExecutor, as_completed

from selenium import webdriver
from selenium.common.exceptions import (
    TimeoutException,
    WebDriverException
)
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.support.ui import WebDriverWait

from utils import (
    CONFIG,
    SCRAPING_CONFIG,
    FEATURES_CONFIG,
    get_domain,
    MAX_RESPONSE_SIZE,
    logger
)

from feeds import robots_allowed
from extractor import extract_article


SELENIUM_CONFIG = SCRAPING_CONFIG.get("selenium", {})

ENABLED = (
    FEATURES_CONFIG.get("selenium_fallback_enabled", True)
    and SELENIUM_CONFIG.get("enabled", True)
)

WORKERS = max(
    1,
    min(int(SELENIUM_CONFIG.get("workers", 3)), 8)
)

MAX_RETRIES = max(
    0,
    int(SELENIUM_CONFIG.get("max_retries", 2))
)

PAGE_TIMEOUT = max(
    5,
    int(SELENIUM_CONFIG.get("page_load_timeout", 25))
)

CONTENT_WAIT = max(
    2,
    int(SELENIUM_CONFIG.get("content_wait_timeout", 12))
)

BATCH_SIZE = max(
    1,
    int(SELENIUM_CONFIG.get("batch_size", 50))
)

REQUEST_DELAY = max(
    0.0,
    float(SELENIUM_CONFIG.get("request_delay_seconds", 1.5))
)

MIN_CONTENT = int(
    SCRAPING_CONFIG.get("minimum_content_characters", 300)
)

MAX_WORKERS_PER_DOMAIN = max(
    1,
    int(SCRAPING_CONFIG.get("max_workers_per_domain", 5))
)


class SeleniumScraper:

    def __init__(self, database):
        self.db = database
        self.target = int(CONFIG.get("target_articles", 110000))
        self.saved_count = database.article_count()

        self.lock = threading.RLock()
        self.stop_event = threading.Event()

        self.domain_semaphores = {}
        self.domain_next_time = {}
        self.domain_registry_lock = threading.Lock()

        self.stats = {
            "processed": 0,
            "saved": 0,
            "duplicates": 0,
            "failed": 0,
            "robots_blocked": 0
        }

    def get_domain_semaphore(self, domain):
        with self.domain_registry_lock:
            if domain not in self.domain_semaphores:
                self.domain_semaphores[domain] = threading.BoundedSemaphore(
                    MAX_WORKERS_PER_DOMAIN
                )
            return self.domain_semaphores[domain]

    def enforce_delay(self, url):
        domain = get_domain(url)

        with self.domain_registry_lock:
            next_time = self.domain_next_time.get(domain, 0.0)
            now = time.monotonic()
            wait_time = max(0.0, next_time - now)

            self.domain_next_time[domain] = (
                max(now, next_time) + REQUEST_DELAY
            )

        return not self.stop_event.wait(wait_time)

    def create_driver(self):
        options = Options()

        if SELENIUM_CONFIG.get("headless", True):
            options.add_argument("--headless=new")

        for argument in (
            "--disable-gpu",
            "--no-sandbox",
            "--disable-dev-shm-usage",
            "--window-size=1920,1080",
            "--disable-notifications",
            "--disable-popup-blocking",
            "--disable-extensions",
            "--disable-background-networking"
        ):
            options.add_argument(argument)

        options.page_load_strategy = "eager"

        driver = webdriver.Chrome(options=options)
        driver.set_page_load_timeout(PAGE_TIMEOUT)
        driver.set_script_timeout(CONTENT_WAIT)

        return driver

    def load_page(self, driver, url):
        try:
            driver.get(url)
        except TimeoutException:
            try:
                driver.execute_script("window.stop();")
            except WebDriverException:
                pass

        if self.stop_event.is_set():
            return None

        try:
            WebDriverWait(driver, CONTENT_WAIT).until(
                lambda d: d.execute_script(
                    "return document.readyState"
                ) in ("interactive", "complete")
            )
        except TimeoutException:
            pass

        try:
            WebDriverWait(driver, CONTENT_WAIT).until(
                lambda d: d.execute_script("""
                    return document.body &&
                    document.body.innerText.length >= arguments[0];
                """, MIN_CONTENT)
            )
        except TimeoutException:
            logger.debug("Dynamic content wait expired | %s", url)

        return driver.page_source

    def scrape_one(self, item):
        url = item["url"]
        source = item.get("source", "Unknown")

        if self.stop_event.is_set():
            return

        if not self.db.mark_selenium_processing(url):
            return

        driver = None
        semaphore = self.get_domain_semaphore(get_domain(url))
        acquired = False

        try:
            if not robots_allowed(url):
                self.db.mark_selenium_skipped(
                    url, "Blocked by robots.txt"
                )
                with self.lock:
                    self.stats["robots_blocked"] += 1
                return

            if self.stop_event.is_set():
                self.db.mark_selenium_failed(
                    url, "Stopped before browser request"
                )
                return

            acquired = semaphore.acquire(
                timeout=PAGE_TIMEOUT + CONTENT_WAIT
            )

            if not acquired:
                raise TimeoutError("Domain browser concurrency limit wait expired")

            if not self.enforce_delay(url):
                raise InterruptedError("Scraper stopped before browser request")

            driver = self.create_driver()
            page_html = self.load_page(driver, url)

            if not page_html:
                raise ValueError("Empty Selenium page source")

            if len(page_html.encode("utf-8")) > MAX_RESPONSE_SIZE:
                raise ValueError("Rendered HTML exceeds response size limit")

            final_url = driver.current_url or url

            if self.stop_event.is_set():
                return

            article = extract_article(page_html, final_url, source)

            if not article:
                raise ValueError("No valid article extracted")

            if len(article.get("content", "").strip()) < MIN_CONTENT:
                raise ValueError("Dynamic content below minimum length")

            article["url"] = url

            result = self.db.save_article(article)

            with self.lock:
                if result == "saved":
                    self.saved_count += 1
                    self.stats["saved"] += 1
                elif result == "duplicate":
                    self.stats["duplicates"] += 1
                else:
                    raise ValueError(f"Article rejected: {result}")

                current = self.saved_count

            logger.info(
                "Selenium %s | %s | %s/%s",
                result,
                article.get("title", "")[:70],
                current,
                self.target
            )

        except Exception as exc:
            self.db.mark_selenium_failed(
                url,
                str(exc),
                max_retries=MAX_RETRIES
            )

            with self.lock:
                self.stats["failed"] += 1

            logger.warning("Selenium failed | %s | %s", url, exc)

        finally:
            if driver is not None:
                try:
                    driver.quit()
                except Exception:
                    pass

            if acquired:
                semaphore.release()

            with self.lock:
                self.stats["processed"] += 1

    def run(self):
        if not ENABLED:
            logger.info("Selenium scraper disabled.")
            return

        logger.info("=" * 65)
        logger.info("SELENIUM DYNAMIC SCRAPER STARTED")
        logger.info("Existing articles: %s", self.saved_count)
        logger.info("Target: %s", self.target)
        logger.info("Workers: %s", WORKERS)
        logger.info("=" * 65)

        with ThreadPoolExecutor(
            max_workers=WORKERS,
            thread_name_prefix="selenium-worker"
        ) as executor:

            while not self.stop_event.is_set():
                with self.lock:
                    remaining = self.target - self.saved_count

                if remaining <= 0:
                    break

                items = self.db.get_selenium_pending(
                    min(BATCH_SIZE, remaining),
                    max_retries=MAX_RETRIES
                )

                if not items:
                    logger.info("No more Selenium pending URLs.")
                    break

                futures = [
                    executor.submit(self.scrape_one, item)
                    for item in items
                ]

                for future in as_completed(futures):
                    try:
                        future.result()
                    except Exception:
                        logger.exception("Unexpected Selenium worker error")

                    if self.stop_event.is_set():
                        break

                logger.info(
                    "Selenium progress | %s/%s | %s",
                    self.saved_count,
                    self.target,
                    dict(self.stats)
                )

        logger.info("SELENIUM SCRAPER FINISHED")
        logger.info(
            "Final articles: %s/%s",
            self.saved_count,
            self.target
        )
        logger.info("Statistics: %s", self.stats)

    def stop(self):
        self.stop_event.set()
        logger.warning("Selenium stop requested.")