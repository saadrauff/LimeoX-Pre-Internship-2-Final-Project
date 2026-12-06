
import csv
import sqlite3
import threading

from pathlib import Path
from contextlib import contextmanager

from utils import (
    now_utc,
    logger,
    SCRAPING_CONFIG
)


class Database:

    def __init__(self, db_path, max_retries=None):

        self.path = Path(db_path)

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        if max_retries is None:
            max_retries = SCRAPING_CONFIG.get(
                "max_retries", 2
            )

        self.max_retries = max(
            0,
            min(int(max_retries), 10)
        )

        selenium_config = SCRAPING_CONFIG.get(
            "selenium", {}
        )

        self.selenium_max_retries = max(
            0,
            min(
                int(
                    selenium_config.get(
                        "max_retries",
                        self.max_retries
                    )
                ),
                10
            )
        )

        self.lock = threading.RLock()

        self.initialize()

    # =====================================================
    # RETRY LIMITS
    # =====================================================

    @staticmethod
    def _get_attempt_limit(max_retries):

        return max(
            1,
            int(max_retries) + 1
        )

    @property
    def request_attempt_limit(self):

        return self._get_attempt_limit(
            self.max_retries
        )

    @property
    def selenium_attempt_limit(self):

        return self._get_attempt_limit(
            self.selenium_max_retries
        )

    # =====================================================
    # DATABASE CONNECTION
    # =====================================================

    @contextmanager
    def connect(self):

        conn = sqlite3.connect(
            self.path,
            timeout=60,
            check_same_thread=False
        )

        conn.row_factory = sqlite3.Row

        try:

            conn.execute(
                "PRAGMA busy_timeout = 60000"
            )

            conn.execute(
                "PRAGMA synchronous = NORMAL"
            )

            yield conn

            conn.commit()

        except Exception:

            conn.rollback()
            raise

        finally:

            conn.close()

    # =====================================================
    # TABLE SCHEMA
    # =====================================================

    def initialize(self):

        with self.lock:

            with self.connect() as conn:

                conn.execute(
                    "PRAGMA journal_mode = WAL"
                )

                conn.executescript("""

                    CREATE TABLE IF NOT EXISTS urls (

                        url TEXT PRIMARY KEY,

                        source TEXT,

                        status TEXT DEFAULT 'pending',

                        attempts INTEGER DEFAULT 0,

                        selenium_attempts INTEGER DEFAULT 0,

                        discovered_at TEXT,

                        updated_at TEXT,

                        error TEXT

                    );


                    CREATE TABLE IF NOT EXISTS articles (

                        id INTEGER PRIMARY KEY AUTOINCREMENT,

                        article_id TEXT UNIQUE,

                        title TEXT NOT NULL,

                        url TEXT UNIQUE,

                        source TEXT,

                        author TEXT,

                        description TEXT,

                        content TEXT NOT NULL,

                        published_datetime TEXT,

                        published_date TEXT,

                        published_time TEXT,

                        image_url TEXT,

                        language TEXT,

                        scraped_at TEXT,

                        content_hash TEXT UNIQUE

                    );


                    CREATE INDEX IF NOT EXISTS
                    idx_urls_status
                    ON urls(status, attempts);


                    CREATE INDEX IF NOT EXISTS
                    idx_urls_selenium_status
                    ON urls(status, selenium_attempts);


                    CREATE INDEX IF NOT EXISTS
                    idx_articles_source
                    ON articles(source);

                """)

                self._migrate_urls_table(conn)
                self._migrate_articles_table(conn)

                self._recover_interrupted_jobs(conn)
                self._recover_completed_articles(conn)

        logger.info(
            "SQLite database initialized | %s",
            self.path
        )

    # =====================================================
    # URL TABLE MIGRATION
    # =====================================================

    def _migrate_urls_table(self, conn):

        existing_columns = {
            row["name"]
            for row in conn.execute(
                "PRAGMA table_info(urls)"
            ).fetchall()
        }

        migrations = {

            "source": "TEXT",

            "status": "TEXT DEFAULT 'pending'",

            "attempts": "INTEGER DEFAULT 0",

            "selenium_attempts": "INTEGER DEFAULT 0",

            "discovered_at": "TEXT",

            "updated_at": "TEXT",

            "error": "TEXT"

        }

        for column, definition in migrations.items():

            if column not in existing_columns:

                conn.execute(
                    f"""
                    ALTER TABLE urls
                    ADD COLUMN {column} {definition}
                    """
                )

                logger.info(
                    "Database migration | urls.%s added",
                    column
                )

        conn.execute("""

            CREATE INDEX IF NOT EXISTS
            idx_urls_status
            ON urls(status, attempts)

        """)

        conn.execute("""

            CREATE INDEX IF NOT EXISTS
            idx_urls_selenium_status
            ON urls(status, selenium_attempts)

        """)

    # =====================================================
    # ARTICLES TABLE MIGRATION
    # =====================================================

    def _migrate_articles_table(self, conn):

        existing_columns = {
            row["name"]
            for row in conn.execute(
                "PRAGMA table_info(articles)"
            ).fetchall()
        }

        migrations = {

            "article_id": "TEXT",

            "title": "TEXT",

            "url": "TEXT",

            "source": "TEXT",

            "author": "TEXT",

            "description": "TEXT",

            "content": "TEXT",

            "published_datetime": "TEXT",

            "published_date": "TEXT",

            "published_time": "TEXT",

            "image_url": "TEXT",

            "language": "TEXT",

            "scraped_at": "TEXT",

            "content_hash": "TEXT"

        }

        for column, definition in migrations.items():

            if column not in existing_columns:

                conn.execute(
                    f"""
                    ALTER TABLE articles
                    ADD COLUMN {column} {definition}
                    """
                )

                logger.info(
                    "Database migration | articles.%s added",
                    column
                )

        conn.execute("""

            CREATE INDEX IF NOT EXISTS
            idx_articles_source
            ON articles(source)

        """)

        conn.execute("""

            CREATE INDEX IF NOT EXISTS
            idx_articles_url
            ON articles(url)

        """)

        conn.execute("""

            CREATE INDEX IF NOT EXISTS
            idx_articles_content_hash
            ON articles(content_hash)

        """)

    # =====================================================
    # RECOVER INTERRUPTED JOBS
    # =====================================================

    def _recover_interrupted_jobs(self, conn):

        timestamp = now_utc()

        # ---------------------------------------------
        # REQUESTS RECOVERY
        # ---------------------------------------------

        conn.execute("""

            UPDATE urls

            SET status = CASE

                WHEN attempts < ?
                THEN 'retry'

                ELSE 'failed'

            END,

            updated_at = ?,

            error = 'Recovered interrupted Requests job'

            WHERE status = 'processing'

        """, (
            self.request_attempt_limit,
            timestamp
        ))

        # ---------------------------------------------
        # SELENIUM RECOVERY
        # ---------------------------------------------

        conn.execute("""

            UPDATE urls

            SET status = CASE

                WHEN selenium_attempts < ?
                THEN 'selenium_retry'

                ELSE 'selenium_failed'

            END,

            updated_at = ?,

            error = 'Recovered interrupted Selenium job'

            WHERE status = 'selenium_processing'

        """, (
            self.selenium_attempt_limit,
            timestamp
        ))

    # =====================================================
    # RECOVER COMPLETED ARTICLES
    # =====================================================

    def _recover_completed_articles(self, conn):

        conn.execute("""

            UPDATE urls

            SET status = 'completed',

                updated_at = ?,

                error = NULL

            WHERE url IN (

                SELECT url

                FROM articles

                WHERE url IS NOT NULL

            )

        """, (now_utc(),))

    # =====================================================
    # ADD DISCOVERED URLS
    # =====================================================

    def add_urls(self, rows):

        added = 0
        timestamp = now_utc()

        with self.lock:

            with self.connect() as conn:

                for item in rows:

                    if not item:
                        continue

                    if isinstance(item, dict):

                        url = item.get("url")

                        source = item.get(
                            "source",
                            "Unknown"
                        )

                    else:

                        try:
                            url, source = item

                        except (TypeError, ValueError):
                            continue

                    if not url:
                        continue

                    url = str(url).strip()

                    if not url:
                        continue

                    source = str(
                        source or "Unknown"
                    ).strip()

                    cursor = conn.execute("""

                        INSERT OR IGNORE INTO urls

                        (
                            url,
                            source,
                            status,
                            attempts,
                            selenium_attempts,
                            discovered_at,
                            updated_at
                        )

                        VALUES (
                            ?,
                            ?,
                            'pending',
                            0,
                            0,
                            ?,
                            ?
                        )

                    """, (
                        url,
                        source,
                        timestamp,
                        timestamp
                    ))

                    added += max(
                        0,
                        cursor.rowcount
                    )

        logger.info(
            "New URLs added: %s",
            added
        )

        return added

    # =====================================================
    # REQUESTS QUEUE
    # =====================================================

    def get_pending(self, limit):

        limit = max(
            1,
            int(limit)
        )

        with self.connect() as conn:

            rows = conn.execute("""

                SELECT

                    url,

                    source,

                    attempts

                FROM urls

                WHERE status IN (
                    'pending',
                    'retry'
                )

                AND attempts < ?

                ORDER BY discovered_at

                LIMIT ?

            """, (
                self.request_attempt_limit,
                limit
            )).fetchall()

            return [
                dict(row)
                for row in rows
            ]

    # =====================================================
    # REQUESTS PROCESSING
    # =====================================================

    def mark_processing(self, url):

        with self.lock:

            with self.connect() as conn:

                cursor = conn.execute("""

                    UPDATE urls

                    SET status = 'processing',

                        attempts = attempts + 1,

                        updated_at = ?,

                        error = NULL

                    WHERE url = ?

                    AND status IN (
                        'pending',
                        'retry'
                    )

                    AND attempts < ?

                """, (
                    now_utc(),
                    url,
                    self.request_attempt_limit
                ))

                return cursor.rowcount == 1

    # =====================================================
    # REQUESTS FAILED
    # =====================================================

    def mark_failed(self, url, error):

        error = str(error)[:1000]

        with self.lock:

            with self.connect() as conn:

                row = conn.execute("""

                    SELECT

                        attempts,

                        status

                    FROM urls

                    WHERE url = ?

                """, (url,)).fetchone()

                if not row:
                    return False

                if row["status"] != "processing":
                    return False

                attempts = row["attempts"]

                status = (
                    "retry"
                    if attempts < self.request_attempt_limit
                    else "failed"
                )

                cursor = conn.execute("""

                    UPDATE urls

                    SET status = ?,

                        updated_at = ?,

                        error = ?

                    WHERE url = ?

                    AND status = 'processing'

                """, (
                    status,
                    now_utc(),
                    error,
                    url
                ))

                return cursor.rowcount == 1

    # =====================================================
    # DYNAMIC CONTENT CANDIDATE
    # =====================================================

    def mark_dynamic_candidate(self, url, reason):

        reason = str(reason)[:1000]

        with self.lock:

            with self.connect() as conn:

                cursor = conn.execute("""

                    UPDATE urls

                    SET status = 'selenium_pending',

                        updated_at = ?,

                        error = ?

                    WHERE url = ?

                    AND status IN (

                        'processing',

                        'retry',

                        'pending',

                        'failed'

                    )

                """, (
                    now_utc(),
                    reason,
                    url
                ))

                return cursor.rowcount == 1

    queue_for_selenium = mark_dynamic_candidate

    # =====================================================
    # SKIPPED URLS
    # =====================================================

    def mark_skipped(self, url, reason):

        reason = str(reason)[:1000]

        with self.lock:

            with self.connect() as conn:

                cursor = conn.execute("""

                    UPDATE urls

                    SET status = 'skipped',

                        updated_at = ?,

                        error = ?

                    WHERE url = ?

                    AND status NOT IN (

                        'completed',

                        'duplicate',

                        'skipped',

                        'selenium_failed'

                    )

                """, (
                    now_utc(),
                    reason,
                    url
                ))

                return cursor.rowcount == 1

    # =====================================================
    # SELENIUM QUEUE
    # =====================================================

    def get_selenium_pending(
        self,
        limit,
        max_retries=None
    ):

        limit = max(
            1,
            int(limit)
        )

        if max_retries is None:

            attempt_limit = (
                self.selenium_attempt_limit
            )

        else:

            attempt_limit = self._get_attempt_limit(
                max_retries
            )

        with self.connect() as conn:

            rows = conn.execute("""

                SELECT

                    url,

                    source,

                    attempts,

                    selenium_attempts

                FROM urls

                WHERE status IN (

                    'selenium_pending',

                    'selenium_retry'

                )

                AND selenium_attempts < ?

                ORDER BY discovered_at

                LIMIT ?

            """, (
                attempt_limit,
                limit
            )).fetchall()

            return [
                dict(row)
                for row in rows
            ]

    # =====================================================
    # SELENIUM PROCESSING
    # =====================================================

    def mark_selenium_processing(self, url):

        with self.lock:

            with self.connect() as conn:

                cursor = conn.execute("""

                    UPDATE urls

                    SET status = 'selenium_processing',

                        selenium_attempts =
                            selenium_attempts + 1,

                        updated_at = ?,

                        error = NULL

                    WHERE url = ?

                    AND status IN (

                        'selenium_pending',

                        'selenium_retry'

                    )

                    AND selenium_attempts < ?

                """, (
                    now_utc(),
                    url,
                    self.selenium_attempt_limit
                ))

                return cursor.rowcount == 1

    # =====================================================
    # SELENIUM FAILED
    # =====================================================

    def mark_selenium_failed(
        self,
        url,
        error,
        max_retries=None
    ):

        error = str(error)[:1000]

        if max_retries is None:

            attempt_limit = (
                self.selenium_attempt_limit
            )

        else:

            attempt_limit = self._get_attempt_limit(
                max_retries
            )

        with self.lock:

            with self.connect() as conn:

                row = conn.execute("""

                    SELECT

                        selenium_attempts,

                        status

                    FROM urls

                    WHERE url = ?

                """, (url,)).fetchone()

                if not row:
                    return False

                if row["status"] != "selenium_processing":
                    return False

                attempts = row["selenium_attempts"]

                status = (
                    "selenium_retry"
                    if attempts < attempt_limit
                    else "selenium_failed"
                )

                cursor = conn.execute("""

                    UPDATE urls

                    SET status = ?,

                        updated_at = ?,

                        error = ?

                    WHERE url = ?

                    AND status = 'selenium_processing'

                """, (
                    status,
                    now_utc(),
                    error,
                    url
                ))

                return cursor.rowcount == 1

    # =====================================================
    # SELENIUM SKIPPED
    # =====================================================

    def mark_selenium_skipped(self, url, reason):

        reason = str(reason)[:1000]

        with self.lock:

            with self.connect() as conn:

                cursor = conn.execute("""

                    UPDATE urls

                    SET status = 'skipped',

                        updated_at = ?,

                        error = ?

                    WHERE url = ?

                    AND status = 'selenium_processing'

                """, (
                    now_utc(),
                    reason,
                    url
                ))

                return cursor.rowcount == 1

    # =====================================================
    # SAVE ARTICLE
    # =====================================================

    def save_article(self, article):

        if not isinstance(article, dict):

            raise TypeError(
                "Article must be a dictionary."
            )

        url = article.get("url")
        title = article.get("title")
        content = article.get("content")

        if not url or not title or not content:

            logger.warning(
                "Article rejected: missing URL, title or content."
            )

            return "invalid"

        url = str(url).strip()
        title = str(title).strip()
        content = str(content).strip()

        if not url or not title or not content:
            return "invalid"

        columns = [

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

        values = [
            article.get(column)
            for column in columns
        ]

        placeholders = ",".join(
            ["?"] * len(columns)
        )

        with self.lock:

            with self.connect() as conn:

                # -------------------------------------
                # CHECK DUPLICATE URL
                # -------------------------------------

                existing_url = conn.execute("""

                    SELECT id

                    FROM articles

                    WHERE url = ?

                    LIMIT 1

                """, (url,)).fetchone()

                if existing_url:

                    self._mark_duplicate(
                        conn,
                        url,
                        "Duplicate article URL"
                    )

                    return "duplicate"

                # -------------------------------------
                # CHECK DUPLICATE CONTENT
                # -------------------------------------

                content_hash = article.get(
                    "content_hash"
                )

                if content_hash:

                    existing_hash = conn.execute("""

                        SELECT id

                        FROM articles

                        WHERE content_hash = ?

                        LIMIT 1

                    """, (
                        content_hash,
                    )).fetchone()

                    if existing_hash:

                        self._mark_duplicate(
                            conn,
                            url,
                            "Duplicate article content hash"
                        )

                        return "duplicate"

                # -------------------------------------
                # CHECK DUPLICATE ARTICLE ID
                # -------------------------------------

                article_id = article.get(
                    "article_id"
                )

                if article_id:

                    existing_id = conn.execute("""

                        SELECT id

                        FROM articles

                        WHERE article_id = ?

                        LIMIT 1

                    """, (
                        article_id,
                    )).fetchone()

                    if existing_id:

                        self._mark_duplicate(
                            conn,
                            url,
                            "Duplicate article identifier"
                        )

                        return "duplicate"

                # -------------------------------------
                # INSERT ARTICLE
                # -------------------------------------

                try:

                    conn.execute(

                        f"""

                        INSERT INTO articles

                        ({",".join(columns)})

                        VALUES ({placeholders})

                        """,

                        values

                    )

                except sqlite3.IntegrityError as exc:

                    logger.warning(
                        "Article insertion conflict | %s | %s",
                        url,
                        exc
                    )

                    self._mark_duplicate(
                        conn,
                        url,
                        "Article uniqueness constraint conflict"
                    )

                    return "duplicate"

                # -------------------------------------
                # MARK URL COMPLETED
                # -------------------------------------

                conn.execute("""

                    UPDATE urls

                    SET status = 'completed',

                        updated_at = ?,

                        error = NULL

                    WHERE url = ?

                """, (
                    now_utc(),
                    url
                ))

                return "saved"

    # =====================================================
    # DUPLICATE STATUS HELPER
    # =====================================================

    @staticmethod
    def _mark_duplicate(conn, url, reason):

        conn.execute("""

            UPDATE urls

            SET status = 'duplicate',

                updated_at = ?,

                error = ?

            WHERE url = ?

            AND status != 'completed'

        """, (
            now_utc(),
            str(reason)[:1000],
            url
        ))

    # =====================================================
    # ARTICLE COUNT
    # =====================================================

    def article_count(self):

        with self.connect() as conn:

            return conn.execute("""

                SELECT COUNT(*)

                FROM articles

            """).fetchone()[0]

    # =====================================================
    # URL COUNTS
    # =====================================================

    def counts(self):

        with self.connect() as conn:

            article_count = conn.execute("""

                SELECT COUNT(*)

                FROM articles

            """).fetchone()[0]

            states = {

                row["status"]: row["total"]

                for row in conn.execute("""

                    SELECT

                        status,

                        COUNT(*) AS total

                    FROM urls

                    GROUP BY status

                """)

            }

            return {

                "articles": article_count,

                "url_states": states

            }

    # =====================================================
    # EXPORT CSV
    # =====================================================

    def export_csv(self, filepath):

        filepath = Path(filepath)

        filepath.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        temporary = filepath.with_suffix(
            filepath.suffix + ".tmp"
        )

        columns = [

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

        try:

            with self.connect() as conn:

                with temporary.open(
                    "w",
                    newline="",
                    encoding="utf-8-sig"
                ) as file:

                    writer = csv.DictWriter(
                        file,
                        fieldnames=columns,
                        extrasaction="ignore"
                    )

                    writer.writeheader()

                    cursor = conn.execute(
                        "SELECT "
                        + ",".join(columns)
                        + " FROM articles ORDER BY id"
                    )

                    while True:

                        rows = cursor.fetchmany(1000)

                        if not rows:
                            break

                        writer.writerows([
                            dict(row)
                            for row in rows
                        ])

            temporary.replace(filepath)

        except Exception:

            temporary.unlink(missing_ok=True)
            raise

        logger.info(
            "CSV export completed | %s",
            filepath
        )

        return filepath

    # =====================================================
    # SUMMARY
    # =====================================================

    def summary(self):

        with self.connect() as conn:

            # -----------------------------------------
            # TOTAL ARTICLES
            # -----------------------------------------

            total = conn.execute("""

                SELECT COUNT(*)

                FROM articles

            """).fetchone()[0]

            # -----------------------------------------
            # SOURCE COUNTS
            # -----------------------------------------

            sources = [

                dict(row)

                for row in conn.execute("""

                    SELECT

                        COALESCE(
                            source,
                            'Unknown'
                        ) AS source,

                        COUNT(*) AS count

                    FROM articles

                    GROUP BY source

                    ORDER BY count DESC

                """)

            ]

            # -----------------------------------------
            # MISSING FIELDS
            # -----------------------------------------

            missing_fields = {}

            fields = [

                "author",

                "description",

                "published_datetime",

                "image_url",

                "language"

            ]

            for field in fields:

                missing_fields[field] = conn.execute(

                    f"""

                    SELECT COUNT(*)

                    FROM articles

                    WHERE {field} IS NULL

                    OR TRIM({field}) = ''

                    """

                ).fetchone()[0]

            # -----------------------------------------
            # URL STATUS COUNTS
            # -----------------------------------------

            states = {

                row["status"]: row["total"]

                for row in conn.execute("""

                    SELECT

                        status,

                        COUNT(*) AS total

                    FROM urls

                    GROUP BY status

                """)

            }

            # -----------------------------------------
            # TOTAL REQUEST ATTEMPTS
            # -----------------------------------------

            request_attempts = conn.execute("""

                SELECT COALESCE(

                    SUM(attempts),

                    0

                )

                FROM urls

            """).fetchone()[0]

            # -----------------------------------------
            # TOTAL SELENIUM ATTEMPTS
            # -----------------------------------------

            selenium_attempts = conn.execute("""

                SELECT COALESCE(

                    SUM(selenium_attempts),

                    0

                )

                FROM urls

            """).fetchone()[0]

            # -----------------------------------------
            # TOTAL DISCOVERED URLS
            # -----------------------------------------

            total_urls = conn.execute("""

                SELECT COUNT(*)

                FROM urls

            """).fetchone()[0]

            return {

                "total_valid_unique_articles": total,

                "total_discovered_urls": total_urls,

                "sources": sources,

                "missing_fields": missing_fields,

                "url_status_counts": states,

                "request_attempts": request_attempts,

                "selenium_attempts": selenium_attempts,

                "request_max_retries": self.max_retries,

                "selenium_max_retries": self.selenium_max_retries,

                "request_retry_limit": self.request_attempt_limit,

                "selenium_retry_limit": self.selenium_attempt_limit

            }
