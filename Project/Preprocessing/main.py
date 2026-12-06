
import os
import json
import time
import logging

from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from dotenv import load_dotenv

from summarizer import GeminiSummarizer


# ==================================================
# PROJECT PATHS
# ==================================================

PREPROCESSING_DIR = Path(__file__).resolve().parent
BASE_DIR = PREPROCESSING_DIR.parent

CONFIG_FILE = PREPROCESSING_DIR / "config.json"


# ==================================================
# LOAD CONFIGURATION
# ==================================================

with open(CONFIG_FILE, "r", encoding="utf-8") as file:
    CONFIG = json.load(file)


def resolve_path(path):

    path = Path(path)

    if path.is_absolute():
        return path

    return BASE_DIR / path


INPUT_FILE = resolve_path(CONFIG["input_file"])
OUTPUT_FILE = resolve_path(CONFIG["output_file"])
CHECKPOINT_FILE = resolve_path(CONFIG["checkpoint_file"])
REPORT_FILE = resolve_path(CONFIG["report_file"])
LOG_FILE = resolve_path(CONFIG["log_file"])


for folder in [
    OUTPUT_FILE.parent,
    CHECKPOINT_FILE.parent,
    REPORT_FILE.parent,
    LOG_FILE.parent
]:
    folder.mkdir(parents=True, exist_ok=True)


# ==================================================
# LOGGING
# ==================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(
            LOG_FILE,
            encoding="utf-8"
        ),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


# ==================================================
# ENVIRONMENT / API KEY
# ==================================================

load_dotenv(PREPROCESSING_DIR / ".env")

API_KEY = os.getenv("GOOGLE_API_KEY")

if not API_KEY:
    raise RuntimeError(
        "GOOGLE_API_KEY not found. "
        "Add it to Preprocessing/.env"
    )


# ==================================================
# REPORT
# ==================================================

START_TIME = time.time()

STARTED_AT = datetime.now(
    timezone.utc
).isoformat()


def write_report(
    total,
    processed,
    failed,
    remaining,
    truncated,
    errors,
    completed_batches
):

    elapsed = time.time() - START_TIME

    report = {

        "project_stage": "article_summarization",

        "provider": CONFIG["provider"],
        "model": CONFIG["model"],

        "started_at_utc": STARTED_AT,

        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "input_file": str(INPUT_FILE),
        "output_file": str(OUTPUT_FILE),

        "total_articles": int(total),

        "processed_articles": int(processed),
        "failed_articles": int(failed),
        "remaining_articles": int(remaining),

        "content_truncated_articles": int(truncated),

        "completed_batches": int(completed_batches),

        "elapsed_seconds": round(elapsed, 2),

        "articles_per_minute": round(
            processed / (elapsed / 60), 2
        ) if elapsed > 0 else 0,

        "configuration": {
            key: value
            for key, value in CONFIG.items()
            if "key" not in key.lower()
            and "secret" not in key.lower()
        },

        "errors": errors[-100:]
    }

    temporary_file = REPORT_FILE.with_suffix(".tmp")

    with open(
        temporary_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    temporary_file.replace(REPORT_FILE)


# ==================================================
# SAVE OUTPUT
# ==================================================

def save_output(dataframe):

    temporary_file = OUTPUT_FILE.with_name(
        OUTPUT_FILE.stem + ".tmp.csv"
    )

    dataframe.to_csv(
        temporary_file,
        index=False,
        encoding="utf-8-sig"
    )

    temporary_file.replace(OUTPUT_FILE)


# ==================================================
# CHECKPOINT RESTORATION
# ==================================================

def load_checkpoint():

    completed = {}

    if not CHECKPOINT_FILE.exists():
        return completed

    logger.info("Restoring checkpoint...")

    with open(
        CHECKPOINT_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            line = line.strip()

            if not line:
                continue

            try:

                record = json.loads(line)

                if record.get("status") != "success":
                    continue

                summary = str(
                    record.get("summary", "")
                ).strip()

                if not summary:
                    continue

                row_id = record.get("row_id")

                article_id = record.get("article_id")

                if row_id is not None:

                    completed[str(row_id)] = summary

                elif article_id is not None:

                    completed[
                        "article:" + str(article_id)
                    ] = summary

            except Exception:

                logger.warning(
                    "Invalid checkpoint line skipped."
                )

    logger.info(
        "Checkpoint summaries restored: %s",
        len(completed)
    )

    return completed


# ==================================================
# CHECKPOINT WRITER
# ==================================================

def append_checkpoint(record):

    with open(
        CHECKPOINT_FILE,
        "a",
        encoding="utf-8"
    ) as file:

        file.write(
            json.dumps(
                record,
                ensure_ascii=False
            ) + "\n"
        )


# ==================================================
# EXISTING OUTPUT RESTORATION
# ==================================================

def restore_existing_output(dataframe):

    if not OUTPUT_FILE.exists():
        return dataframe

    logger.info("Checking existing output CSV...")

    try:

        existing = pd.read_csv(
            OUTPUT_FILE,
            dtype={"article_id": str}
        )

        if (
            "article_id" not in existing.columns
            or "summary" not in existing.columns
        ):
            return dataframe

        existing = existing.dropna(
            subset=["summary"]
        )

        existing = existing[
            existing["summary"].astype(str).str.strip() != ""
        ]

        summary_map = dict(
            zip(
                existing["article_id"].astype(str),
                existing["summary"].astype(str)
            )
        )

        missing_summary = dataframe["summary"].isna()

        dataframe.loc[
            missing_summary,
            "summary"
        ] = dataframe.loc[
            missing_summary,
            "article_id"
        ].astype(str).map(summary_map)

        logger.info(
            "Existing output summaries restored: %s",
            dataframe["summary"].notna().sum()
        )

    except Exception as error:

        logger.warning(
            "Could not restore previous output: %s",
            error
        )

    return dataframe


# ==================================================
# PROCESS ONE BATCH
# ==================================================

def process_batch(summarizer, batch):

    results, truncated_count = summarizer.summarize_batch(
        batch
    )

    return results, truncated_count


# ==================================================
# MAIN
# ==================================================

def main():

    logger.info("=" * 70)
    logger.info("GEMINI AI - NEWS ARTICLE SUMMARIZATION")
    logger.info("=" * 70)

    logger.info("Model: %s", CONFIG["model"])
    logger.info("Batch size: %s", CONFIG["batch_size"])
    logger.info("Parallel workers: %s", CONFIG["max_workers"])

    # ----------------------------------------------
    # LOAD DATA
    # ----------------------------------------------

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_FILE}"
        )

    logger.info("Loading input dataset...")

    dataframe = pd.read_csv(
        INPUT_FILE,
        dtype={"article_id": str}
    )

    dataframe = dataframe.reset_index(drop=True)

    required_columns = [
        "article_id",
        "title",
        "content"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Required columns missing: {missing_columns}"
        )

    # Description is required by the summarization prompt
    # when available, but some sources may not provide it.

    if "description" not in dataframe.columns:

        dataframe["description"] = ""

        logger.warning(
            "Description column missing. "
            "Empty descriptions will be used."
        )

    # ----------------------------------------------
    # PREPARE OUTPUT COLUMNS
    # ----------------------------------------------

    if "summary" not in dataframe.columns:
        dataframe["summary"] = ""

    if "summary_status" not in dataframe.columns:
        dataframe["summary_status"] = "pending"

    dataframe["summary"] = (
        dataframe["summary"]
        .fillna("")
        .astype(str)
    )

    dataframe["summary_status"] = (
        dataframe["summary_status"]
        .fillna("pending")
        .astype(str)
    )

    # ----------------------------------------------
    # RESTORE EXISTING OUTPUT
    # ----------------------------------------------

    dataframe = restore_existing_output(dataframe)

    # ----------------------------------------------
    # RESTORE CHECKPOINT
    # ----------------------------------------------

    checkpoint = load_checkpoint()

    for index in range(len(dataframe)):

        row_id = str(index)

        article_id = str(
            dataframe.at[index, "article_id"]
        )

        checkpoint_summary = checkpoint.get(
            row_id
        )

        if checkpoint_summary is None:

            checkpoint_summary = checkpoint.get(
                "article:" + article_id
            )

        if checkpoint_summary:

            dataframe.at[
                index,
                "summary"
            ] = checkpoint_summary

            dataframe.at[
                index,
                "summary_status"
            ] = "success"

    # ----------------------------------------------
    # MARK PREVIOUSLY COMPLETED ROWS
    # ----------------------------------------------

    existing_summaries = (
        dataframe["summary"].astype(str).str.strip() != ""
    )

    dataframe.loc[
        existing_summaries,
        "summary_status"
    ] = "success"

    # ----------------------------------------------
    # PENDING ARTICLES
    # ----------------------------------------------

    pending_indices = dataframe.index[
        dataframe["summary"].astype(str).str.strip() == ""
    ].tolist()

    total_articles = len(dataframe)

    already_completed = (
        total_articles - len(pending_indices)
    )

    logger.info("-" * 70)
    logger.info("DATASET INFORMATION")
    logger.info("-" * 70)

    logger.info("Total articles: %s", total_articles)

    logger.info(
        "Previously completed: %s",
        already_completed
    )

    logger.info(
        "Remaining articles: %s",
        len(pending_indices)
    )

    if not pending_indices:

        logger.info("All articles are already summarized.")

        save_output(dataframe)

        write_report(
            total_articles,
            already_completed,
            0,
            0,
            0,
            [],
            0
        )

        return

    # ----------------------------------------------
    # INITIALIZE SUMMARIZER
    # ----------------------------------------------

    summarizer = GeminiSummarizer(
        CONFIG,
        API_KEY
    )

    batch_size = int(CONFIG["batch_size"])

    max_workers = int(CONFIG["max_workers"])

    batches = []

    for start in range(
        0,
        len(pending_indices),
        batch_size
    ):

        indices = pending_indices[
            start:start + batch_size
        ]

        articles = []

        for index in indices:

            row = dataframe.loc[index]

            articles.append({

                "_row_id": str(index),

                "article_id": str(
                    row.get("article_id", "")
                ),

                "title": str(
                    row.get("title", "") or ""
                ),

                "description": str(
                    row.get("description", "") or ""
                ),

                "content": str(
                    row.get("content", "") or ""
                )
            })

        batches.append(articles)

    total_batches = len(batches)

    logger.info("Total batches: %s", total_batches)

    logger.info("Starting summarization...")

    # ----------------------------------------------
    # PROCESS BATCHES IN PARALLEL
    # ----------------------------------------------

    failed_articles = 0
    processed_articles = already_completed

    truncated_articles = 0
    completed_batches = 0

    errors = []

    save_every = int(
        CONFIG["save_output_every_batches"]
    )

    report_every = int(
        CONFIG["save_report_every_batches"]
    )

    try:

        with ThreadPoolExecutor(
            max_workers=max_workers
        ) as executor:

            future_to_batch = {

                executor.submit(
                    process_batch,
                    summarizer,
                    batch
                ): batch

                for batch in batches
            }

            for future in as_completed(future_to_batch):

                batch = future_to_batch[future]

                completed_batches += 1

                try:

                    results, truncated_count = future.result()

                    truncated_articles += truncated_count

                    # Save every successful article to checkpoint.

                    for article in batch:

                        row_id = str(
                            article["_row_id"]
                        )

                        article_id = str(
                            article["article_id"]
                        )

                        summary = results[row_id]

                        index = int(row_id)

                        dataframe.at[
                            index,
                            "summary"
                        ] = summary

                        dataframe.at[
                            index,
                            "summary_status"
                        ] = "success"

                        append_checkpoint({

                            "row_id": row_id,

                            "article_id": article_id,

                            "summary": summary,

                            "status": "success",

                            "completed_at_utc": datetime.now(
                                timezone.utc
                            ).isoformat()

                        })

                        processed_articles += 1

                except Exception as error:

                    error_message = str(error)

                    logger.error(
                        "Batch %s failed: %s",
                        completed_batches,
                        error_message
                    )

                    errors.append({
                        "batch": completed_batches,
                        "error": error_message
                    })

                    for article in batch:

                        row_id = str(
                            article["_row_id"]
                        )

                        article_id = str(
                            article["article_id"]
                        )

                        index = int(row_id)

                        dataframe.at[
                            index,
                            "summary_status"
                        ] = "failed"

                        append_checkpoint({

                            "row_id": row_id,

                            "article_id": article_id,

                            "status": "failed",

                            "error": error_message,

                            "completed_at_utc": datetime.now(
                                timezone.utc
                            ).isoformat()

                        })

                        failed_articles += 1

                # ----------------------------------
                # PROGRESS
                # ----------------------------------

                remaining = (
                    total_articles - processed_articles
                )

                logger.info(
                    "Batch %s/%s | Completed: %s/%s | "
                    "Failed: %s | Remaining: %s",
                    completed_batches,
                    total_batches,
                    processed_articles,
                    total_articles,
                    failed_articles,
                    remaining
                )

                # ----------------------------------
                # PERIODIC CSV SAVE
                # ----------------------------------

                if completed_batches % save_every == 0:

                    save_output(dataframe)

                # ----------------------------------
                # PERIODIC REPORT
                # ----------------------------------

                if completed_batches % report_every == 0:

                    write_report(
                        total_articles,
                        processed_articles,
                        failed_articles,
                        remaining,
                        truncated_articles,
                        errors,
                        completed_batches
                    )

    except KeyboardInterrupt:

        logger.warning(
            "Manual interruption detected. "
            "Saving current progress..."
        )

    finally:

        # ------------------------------------------
        # FINAL SAVE
        # ------------------------------------------

        save_output(dataframe)

        final_success = int(
            (
                dataframe["summary_status"] == "success"
            ).sum()
        )

        final_failed = int(
            (
                dataframe["summary_status"] == "failed"
            ).sum()
        )

        final_remaining = total_articles - final_success

        write_report(
            total_articles,
            final_success,
            final_failed,
            final_remaining,
            truncated_articles,
            errors,
            completed_batches
        )

        logger.info("=" * 70)
        logger.info("SUMMARIZATION FINISHED")
        logger.info("=" * 70)

        logger.info("Total articles: %s", total_articles)
        logger.info("Successful: %s", final_success)
        logger.info("Failed: %s", final_failed)
        logger.info("Remaining: %s", final_remaining)

        logger.info("Output: %s", OUTPUT_FILE)
        logger.info("Report: %s", REPORT_FILE)

        logger.info(
            "Elapsed time: %.2f minutes",
            (time.time() - START_TIME) / 60
        )


if __name__ == "__main__":
    main()
