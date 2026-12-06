
import csv
import json
import logging
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from utils import (
    EXPECTED_COLUMNS,
    normalize_article,
    article_fingerprint,
    validate_article,
    setup_logger,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = Path(__file__).resolve().parent / "config.json"


def load_config():
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def resolve_path(value):
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def read_raw_csv(path, logger):
    if not path.exists():
        raise FileNotFoundError(
            f"Raw scraper CSV not found: {path}"
        )

    rows = []

    with path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:

        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise ValueError(
                "Raw CSV is empty or has no header row."
            )

        actual = [
            name.strip() for name in reader.fieldnames
        ]

        missing = [
            column for column in EXPECTED_COLUMNS
            if column not in actual
        ]

        if missing:
            raise ValueError(
                "Raw CSV does not match the approved scraper schema. "
                f"Missing columns: {', '.join(missing)}"
            )

        for row in reader:
            rows.append({
                (key.strip() if key else key): value
                for key, value in row.items()
            })

    logger.info(
        "Raw CSV loaded | records=%s | columns=%s",
        len(rows), len(actual)
    )

    return rows, actual


def is_duplicate(
    article,
    seen_urls,
    seen_hashes,
    seen_fingerprints
):
    url = article.get("url", "").strip().lower()

    content_hash = article.get(
        "content_hash", ""
    ).strip().lower()

    fingerprint = article_fingerprint(article)

    if url and url in seen_urls:
        return True, "duplicate_url"

    if content_hash and content_hash in seen_hashes:
        return True, "duplicate_content_hash"

    if fingerprint and fingerprint in seen_fingerprints:
        return True, "duplicate_fingerprint"

    if url:
        seen_urls.add(url)

    if content_hash:
        seen_hashes.add(content_hash)

    if fingerprint:
        seen_fingerprints.add(fingerprint)

    return False, ""


def write_clean_csv(path, records):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_path = path.with_name(
        path.name + ".tmp"
    )

    try:
        with temp_path.open(
            "w",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=EXPECTED_COLUMNS,
                extrasaction="ignore",
                lineterminator="\n"
            )

            writer.writeheader()
            writer.writerows(records)

        os.replace(temp_path, path)

    finally:
        if temp_path.exists():
            temp_path.unlink()


def write_summary(path, summary):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_path = path.with_name(
        path.name + ".tmp"
    )

    try:
        with temp_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                summary,
                file,
                indent=4,
                ensure_ascii=False
            )

            file.write("\n")

        os.replace(temp_path, path)

    finally:
        if temp_path.exists():
            temp_path.unlink()


def run_cleaning():

    config = load_config()

    logger = setup_logger(
        config.get("log_level", "INFO")
    )

    input_path = resolve_path(
        config["input_csv"]
    )

    output_path = resolve_path(
        config["output_csv"]
    )

    summary_path = resolve_path(
        config["summary_json"]
    )

    logger.info("=" * 65)
    logger.info(
        "NEWS ARTICLE DATA CLEANING AND VALIDATION STARTED"
    )
    logger.info("=" * 65)

    logger.info("Input: %s", input_path)
    logger.info("Output: %s", output_path)

    raw_rows, raw_columns = read_raw_csv(
        input_path,
        logger
    )

    stats = Counter()
    missing_field_counts = Counter()
    removal_reasons = Counter()

    cleaned_records = []

    seen_urls = set()
    seen_hashes = set()
    seen_fingerprints = set()

    for index, raw_row in enumerate(
        raw_rows,
        start=1
    ):

        stats["records_received"] += 1

        # Count missing values before normalization.
        for field in EXPECTED_COLUMNS:

            if (
                raw_row.get(field) is None
                or not str(
                    raw_row.get(field, "")
                ).strip()
            ):
                missing_field_counts[field] += 1

        # Check failed scraping results if a status
        # column is available in the raw CSV.
        raw_status = (
            raw_row.get("status")
            or raw_row.get("scrape_status")
            or raw_row.get("request_status")
            or ""
        )

        failed_statuses = {
            str(value).strip().lower()
            for value in config.get(
                "failed_status_values",
                ["failed", "error", "timeout", "blocked"]
            )
        }

        if str(raw_status).strip().lower() in failed_statuses:

            stats["invalid_records_removed"] += 1

            removal_reasons[
                "failed_scrape_result"
            ] += 1

            continue

        # Normalize article fields.
        article = normalize_article(
            raw_row,
            config
        )

        # Remove completely empty records.
        if (
            not article.get("title")
            and not article.get("content")
        ):

            stats["invalid_records_removed"] += 1

            removal_reasons[
                "empty_record"
            ] += 1

            continue

        # Validate required information.
        valid, reasons = validate_article(
            article,
            config
        )

        if not valid:

            stats["invalid_records_removed"] += 1

            for reason in reasons:
                removal_reasons[reason] += 1

            continue

        # Identify duplicate articles.
        duplicate, duplicate_reason = is_duplicate(
            article,
            seen_urls,
            seen_hashes,
            seen_fingerprints
        )

        if duplicate:

            stats["duplicates_identified"] += 1

            removal_reasons[
                duplicate_reason
            ] += 1

            continue

        cleaned_records.append(article)

        stats["valid_records_remaining"] += 1

        # Processing progress.
        interval = int(
            config.get("progress_interval", 10000)
        )

        if index % interval == 0:

            logger.info(
                "Progress | processed=%s/%s | valid=%s | removed=%s",
                index,
                len(raw_rows),
                len(cleaned_records),
                stats["records_received"] - len(cleaned_records)
            )

    # Final validation before saving.
    for number, article in enumerate(
        cleaned_records,
        start=1
    ):

        valid, reasons = validate_article(
            article,
            config
        )

        if not valid:
            raise RuntimeError(
                f"Final validation failed at output row "
                f"{number}: {reasons}"
            )

        if list(article.keys()) != EXPECTED_COLUMNS:
            raise RuntimeError(
                f"Unexpected output schema at row {number}."
            )

    # Save cleaned dataset.
    write_clean_csv(
        output_path,
        cleaned_records
    )

    removed_total = (
        stats["invalid_records_removed"]
        + stats["duplicates_identified"]
    )

    records_with_missing_fields = sum(
        1
        for row in raw_rows
        if any(
            not str(row.get(field, "") or "").strip()
            for field in EXPECTED_COLUMNS
        )
    )

    # Cleaning summary.
    summary = {

        "project_stage": "data_cleaning_and_validation",

        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "input_file": (
            str(input_path.relative_to(PROJECT_ROOT))
            if input_path.is_relative_to(PROJECT_ROOT)
            else str(input_path)
        ),

        "output_file": (
            str(output_path.relative_to(PROJECT_ROOT))
            if output_path.is_relative_to(PROJECT_ROOT)
            else str(output_path)
        ),

        "records_received": stats[
            "records_received"
        ],

        "invalid_records_removed": stats[
            "invalid_records_removed"
        ],

        "duplicates_identified": stats[
            "duplicates_identified"
        ],

        "records_removed_total": removed_total,

        "valid_records_remaining": stats[
            "valid_records_remaining"
        ],

        "records_with_missing_fields":
            records_with_missing_fields,

        "missing_values_by_field": {
            field: missing_field_counts.get(field, 0)
            for field in EXPECTED_COLUMNS
        },

        "removal_reasons": dict(
            removal_reasons
        ),

        "cleaning_operations_performed": [

            "UTF-8 and BOM-aware CSV reading",

            "HTML entity decoding and visible-text extraction",

            "Removal of scripts, styles, navigation, header, footer and other non-content HTML",

            "Whitespace and control-character normalization",

            "URL validation and normalization; tracking parameters removed",

            "Publication and scrape datetime normalization where parseable",

            "Missing-value assessment without fabricating optional metadata",

            "Required-field and minimum text-length validation",

            "Optional failed-scrape status filtering when a status field exists",

            "Duplicate detection by normalized URL, content hash and article fingerprint",

            "Stable article ID and content hash generation when absent",

            "Final output schema and record validation"
        ],

        "input_columns": raw_columns,

        "output_columns": EXPECTED_COLUMNS,

        "configuration": config,

        "raw_input_preserved": True,

        "output_encoding": "utf-8-sig"
    }

    # Save JSON summary.
    write_summary(
        summary_path,
        summary
    )

    logger.info("-" * 65)
    logger.info("CLEANING COMPLETED")

    logger.info(
        "Records received: %s",
        stats["records_received"]
    )

    logger.info(
        "Invalid records removed: %s",
        stats["invalid_records_removed"]
    )

    logger.info(
        "Duplicates identified: %s",
        stats["duplicates_identified"]
    )

    logger.info(
        "Valid records remaining: %s",
        stats["valid_records_remaining"]
    )

    logger.info(
        "Clean CSV saved: %s",
        output_path
    )

    logger.info(
        "Summary JSON saved: %s",
        summary_path
    )

    logger.info("=" * 65)


if __name__ == "__main__":

    try:
        run_cleaning()

    except Exception as exc:

        logging.basicConfig(
            level=logging.ERROR,
            format="%(asctime)s | %(levelname)s | %(message)s"
        )

        logging.exception(
            "Data cleaning failed: %s",
            exc
        )

        sys.exit(1)
