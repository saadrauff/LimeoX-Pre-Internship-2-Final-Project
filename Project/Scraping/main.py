import signal
import threading
import time

from utils import (
    CONFIG,
    SCRAPING_CONFIG,
    FEATURES_CONFIG,
    OUTPUT_CONFIG,
    project_path,
    save_json_atomic,
    logger
)

from database import Database
from feeds import discover_all_sources
from request_scraper import RequestScraper
from selenium_scraper import SeleniumScraper


TARGET_ARTICLES = max(
    1,
    int(CONFIG.get("target_articles", 110000))
)

SAVE_INTERVAL = max(
    30,
    int(SCRAPING_CONFIG.get("save_interval_seconds", 300))
)


class ScraperPipeline:

    def __init__(self):
        database_path = project_path(
            OUTPUT_CONFIG.get(
                "database",
                "Model_Result/checkpoint/news_scraper.sqlite3"
            )
        )

        self.db = Database(
            database_path,
            max_retries=SCRAPING_CONFIG.get(
                "max_retries", 2
            )
        )

        self.request_scraper = RequestScraper(self.db)
        self.selenium_scraper = SeleniumScraper(self.db)

        self.stop_event = threading.Event()
        self.monitor_thread = None

        self.last_export_time = 0

    # -----------------------------------------------------
    # SIGNAL HANDLING
    # -----------------------------------------------------

    def handle_shutdown(self, signum, frame):
        logger.warning(
            "Shutdown signal received: %s",
            signum
        )
        self.stop()

    def stop(self):
        if self.stop_event.is_set():
            return

        self.stop_event.set()

        self.request_scraper.stop()
        self.selenium_scraper.stop()

        logger.warning(
            "Pipeline shutdown requested."
        )

    # -----------------------------------------------------
    # DISCOVERY
    # -----------------------------------------------------

    def discover(self):
        logger.info("=" * 70)
        logger.info("NEWS ARTICLE DISCOVERY")
        logger.info("=" * 70)

        candidates = discover_all_sources()

        if not candidates:
            logger.warning(
                "Discovery returned no candidate URLs."
            )
            return 0

        added = self.db.add_urls(candidates)

        logger.info(
            "Discovery finished | Candidates: %s | New URLs: %s",
            len(candidates),
            added
        )

        return len(candidates)

    # -----------------------------------------------------
    # PERIODIC EXPORT
    # -----------------------------------------------------

    def export_results(self):
        csv_path = project_path(
            OUTPUT_CONFIG.get(
                "csv",
                "Scraper_Data/scrapped_data.csv"
            )
        )

        summary_path = project_path(
            OUTPUT_CONFIG.get(
                "summary",
                "Scraper_Data/summary.json"
            )
        )

        self.db.export_csv(csv_path)

        summary = self.db.summary()

        summary.update({
            "project_name": CONFIG.get(
                "project_name",
                "News Article Processing Pipeline"
            ),
            "target_articles": TARGET_ARTICLES,
            "target_reached": (
                summary["total_valid_unique_articles"]
                >= TARGET_ARTICLES
            ),
            "generated_at": time.strftime(
                "%Y-%m-%dT%H:%M:%S"
            ),
            "database_path": str(
                project_path(
                    OUTPUT_CONFIG.get("database", "")
                )
            ),
            "csv_path": str(csv_path)
        })

        save_json_atomic(
            summary_path,
            summary
        )

        self.last_export_time = time.monotonic()

        logger.info(
            "Checkpoint export completed | Articles: %s/%s",
            summary["total_valid_unique_articles"],
            TARGET_ARTICLES
        )

        return summary

    def start_export_monitor(self):
        def monitor():
            while not self.stop_event.wait(10):
                now = time.monotonic()

                if (
                    now - self.last_export_time
                    >= SAVE_INTERVAL
                ):
                    try:
                        self.export_results()
                    except Exception:
                        logger.exception(
                            "Periodic export failed"
                        )

        self.monitor_thread = threading.Thread(
            target=monitor,
            name="export-monitor",
            daemon=True
        )

        self.monitor_thread.start()

    # -----------------------------------------------------
    # PIPELINE
    # -----------------------------------------------------

    def run(self):
        logger.info("=" * 70)
        logger.info("NEWS ARTICLE PROCESSING PIPELINE")
        logger.info("=" * 70)

        logger.info(
            "Target articles: %s",
            TARGET_ARTICLES
        )

        logger.info(
            "Existing articles: %s",
            self.db.article_count()
        )

        logger.info(
            "Resume enabled: %s",
            FEATURES_CONFIG.get("resume_enabled", True)
        )

        logger.info(
            "Continuous saving enabled: %s",
            FEATURES_CONFIG.get("continuous_saving", True)
        )

        self.start_export_monitor()

        try:
            current_count = self.db.article_count()

            # Discover URLs only when more articles are required.
            if current_count < TARGET_ARTICLES:
                self.discover()

            if self.stop_event.is_set():
                return

            # Stage 1: Static HTML scraping.
            if FEATURES_CONFIG.get("requests_enabled", True):
                logger.info(
                    "Starting primary Requests scraping stage."
                )
                self.request_scraper.run()

            if self.stop_event.is_set():
                return

            current_count = self.db.article_count()

            logger.info(
                "Requests stage completed | Articles: %s/%s",
                current_count,
                TARGET_ARTICLES
            )

            # Stage 2: Dynamic HTML fallback.
            if (
                current_count < TARGET_ARTICLES
                and FEATURES_CONFIG.get(
                    "selenium_fallback_enabled", True
                )
            ):
                logger.info(
                    "Starting Selenium fallback stage."
                )
                self.selenium_scraper.run()

            # Final export.
            summary = self.export_results()

            logger.info("=" * 70)
            logger.info("PIPELINE FINISHED")
            logger.info(
                "Final unique articles: %s/%s",
                summary["total_valid_unique_articles"],
                TARGET_ARTICLES
            )
            logger.info(
                "Target reached: %s",
                summary["target_reached"]
            )
            logger.info(
                "URL status counts: %s",
                summary["url_status_counts"]
            )
            logger.info("=" * 70)

        except KeyboardInterrupt:
            logger.warning(
                "Keyboard interruption received."
            )
            self.stop()

        except Exception:
            logger.exception(
                "Pipeline encountered a fatal error."
            )
            self.stop()
            raise

        finally:
            if self.monitor_thread:
                self.stop_event.set()
                self.monitor_thread.join(timeout=15)

            try:
                self.export_results()
            except Exception:
                logger.exception(
                    "Final export failed."
                )


def main():
    pipeline = ScraperPipeline()

    signal.signal(
        signal.SIGINT,
        pipeline.handle_shutdown
    )

    if hasattr(signal, "SIGTERM"):
        signal.signal(
            signal.SIGTERM,
            pipeline.handle_shutdown
        )

    pipeline.run()


if __name__ == "__main__":
    main()