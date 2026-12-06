
import os
import json
import time
import random
import logging
import re

from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
from dotenv import load_dotenv
from groq import Groq


BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_FILE = BASE_DIR / "Clustering" / "config.json"

load_dotenv(BASE_DIR / ".env")


def setup_logging(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(
                output_dir / "labeling.log",
                encoding="utf-8"
            ),
            logging.StreamHandler()
        ],
        force=True
    )

    return logging.getLogger("ClusterLabeling")


def load_configuration():
    if not CONFIG_FILE.is_file():
        raise FileNotFoundError(
            f"Configuration not found: {CONFIG_FILE}"
        )

    with open(CONFIG_FILE, "r", encoding="utf-8") as file:
        config = json.load(file)

    labeling = config.get("labeling", {})

    if not labeling.get("enabled", True):
        raise RuntimeError("Cluster labeling is disabled.")

    return labeling


def resolve_path(value):
    path = Path(value)

    if not path.is_absolute():
        path = BASE_DIR / path

    return path


def save_json_atomic(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = path.with_suffix(path.suffix + ".tmp")

    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
            default=str
        )

    os.replace(temp_path, path)


def load_checkpoint(path, resume=True):
    if not resume or not path.exists():
        return {}

    try:
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)

        return data if isinstance(data, dict) else {}

    except (json.JSONDecodeError, OSError):
        return {}


def save_dataframe_atomic(dataframe, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = path.with_name(
        path.stem + ".tmp" + path.suffix
    )

    dataframe.to_csv(
        temp_path,
        index=False,
        encoding="utf-8-sig"
    )

    os.replace(temp_path, path)


def find_column(dataframe, candidates):
    for column in candidates:
        if column in dataframe.columns:
            return column

    return None


def safe_text(value, max_chars=None):
    if value is None:
        return ""

    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    value = str(value).strip()

    if max_chars is not None:
        value = value[:max_chars]

    return value


def normalize_cluster_id(value):
    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    try:
        number = float(value)

        if number.is_integer():
            return str(int(number))

    except (ValueError, TypeError):
        pass

    return str(value).strip()


def is_noise_cluster(value, noise_label=-1):
    normalized = normalize_cluster_id(value)

    if normalized is None:
        return False

    try:
        return float(normalized) == float(noise_label)
    except (ValueError, TypeError):
        return normalized == str(noise_label)


def safe_column_name(value):
    return re.sub(
        r"[^a-zA-Z0-9_]+",
        "_",
        str(value)
    ).strip("_").lower()


def get_cluster_metadata(cluster_column):
    if cluster_column.startswith("tfidf_only_"):
        representation = "tfidf_only"
        algorithm = cluster_column[
            len("tfidf_only_"):-len("_cluster_id")
        ]

    elif cluster_column.startswith("semantic_only_"):
        representation = "semantic_only"
        algorithm = cluster_column[
            len("semantic_only_"):-len("_cluster_id")
        ]

    elif cluster_column.startswith("hybrid_"):
        representation = "hybrid"
        algorithm = cluster_column[
            len("hybrid_"):-len("_cluster_id")
        ]

    else:
        representation = "unknown"
        algorithm = cluster_column.removesuffix("_cluster_id")

    return representation, algorithm


def discover_cluster_columns(dataframe, configured_columns):
    """
    Prefer configured columns that exist.
    Also discover newly generated DBSCAN columns automatically.
    """
    discovered = [
        column
        for column in dataframe.columns
        if column.endswith("_cluster_id")
    ]

    configured = [
        column
        for column in configured_columns
        if column in dataframe.columns
    ]

    return list(dict.fromkeys(configured + discovered))


def select_representative_articles(
    group_data,
    title_column,
    summary_column,
    count,
    random_seed,
    max_title_chars,
    max_summary_chars
):
    articles = group_data.copy()

    articles["_title"] = articles[title_column].apply(
        lambda value: safe_text(value, max_title_chars)
    )

    articles["_summary"] = articles[summary_column].apply(
        lambda value: safe_text(value, max_summary_chars)
    )

    articles = articles[
        articles["_title"].str.len() > 0
    ].copy()

    articles = articles.drop_duplicates(
        subset=["_title"]
    )

    if articles.empty:
        raise ValueError(
            "No valid article titles are available in this cluster."
        )

    # Prefer articles that have both a title and a summary.
    with_summary = articles[
        articles["_summary"].str.len() > 0
    ]

    if len(with_summary) >= min(count, len(articles)):
        articles = with_summary

    selected = articles.sample(
        n=min(int(count), len(articles)),
        random_state=int(random_seed)
    )

    return [
        {
            "title": row["_title"],
            "summary": row["_summary"]
        }
        for _, row in selected.iterrows()
    ]


def build_prompt(
    articles,
    categories,
    representation,
    algorithm,
    cluster_id
):
    category_text = "\n".join(
        f"- {category}"
        for category in categories
    )

    article_text = []

    for index, article in enumerate(articles, start=1):
        article_text.append(
            f"""
ARTICLE {index}

TITLE:
{article['title']}

SUMMARY:
{article['summary']}
"""
        )

    return f"""
You are an expert news classification and clustering analyst.

Identify the dominant broad news category represented by
the complete group of articles below.

REPRESENTATION: {representation}
ALGORITHM: {algorithm}
CLUSTER ID: {cluster_id}

AVAILABLE CATEGORIES:
{category_text}

ARTICLES:
{"".join(article_text)}

RULES:
1. Select exactly one category from the available categories.
2. Never create a new category.
3. Identify the common subject across multiple articles.
4. Do not classify the cluster based on one article alone.
5. Do not use a company, person, product, event, or organization
   as the broad category.
6. The description must explain the common subject of the cluster.
7. Return 3 to 8 specific key topics.
8. Confidence must be a number between 0 and 1.
9. If the articles cover different topics, identify the dominant
   common category or use Other if no category fits.
10. Keep the description concise and understandable.

Return ONLY valid JSON:
{{
    "category": "Technology",
    "description": "News covering developments in technology and digital innovation.",
    "key_topics": [
        "Artificial Intelligence",
        "Software",
        "Cybersecurity"
    ],
    "confidence": 0.95
}}
"""


def validate_response(result, categories, config):
    if not isinstance(result, dict):
        raise ValueError("The model response is not a JSON object.")

    category = safe_text(result.get("category"))

    matched_category = next(
        (
            item for item in categories
            if item.lower() == category.lower()
        ),
        None
    )

    if matched_category is None:
        raise ValueError(
            f"Invalid broad category returned: {category}"
        )

    description = safe_text(result.get("description"))

    minimum_description = int(
        config.get("minimum_description_chars", 20)
    )

    if len(description) < minimum_description:
        raise ValueError(
            "Cluster description is too short."
        )

    topics = result.get("key_topics", [])

    if not isinstance(topics, list):
        raise ValueError("key_topics must be a list.")

    topics = list(dict.fromkeys(
        safe_text(topic)
        for topic in topics
        if safe_text(topic)
    ))

    minimum_topics = int(
        config.get("minimum_key_topics", 3)
    )

    if len(topics) < minimum_topics:
        raise ValueError(
            f"At least {minimum_topics} key topics are required."
        )

    try:
        confidence = float(result.get("confidence", 0))
    except (ValueError, TypeError):
        confidence = 0.0

    if not 0 <= confidence <= 1:
        confidence = 0.0

    threshold = float(
        config.get("low_confidence_threshold", 0.60)
    )

    return {
        "category": matched_category,
        "description": description,
        "key_topics": topics[:8],
        "confidence": confidence,
        "manual_review_required": confidence < threshold
    }


def create_groq_client(config):
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY not found. Add it to the project root .env file."
        )

    return Groq(
        api_key=api_key,
        timeout=int(config.get("request_timeout", 120)),
        max_retries=0
    )


def generate_cluster_label(
    client,
    config,
    articles,
    categories,
    representation,
    algorithm,
    cluster_id,
    logger
):
    prompt = build_prompt(
        articles,
        categories,
        representation,
        algorithm,
        cluster_id
    )

    max_retries = int(config.get("max_retries", 5))
    retry_delay = float(config.get("retry_delay_seconds", 3))
    model = config.get("model", "openai/gpt-oss-20b")

    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a professional news clustering "
                            "analyst. Return valid JSON only. "
                            "Use only the supplied categories."
                        )
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                response_format={"type": "json_object"},
                max_completion_tokens=1200
            )

            content = response.choices[0].message.content

            if not content:
                raise ValueError("Empty Groq response.")

            return validate_response(
                json.loads(content),
                categories,
                config
            )

        except Exception as error:
            logger.warning(
                "Groq attempt %s/%s failed | cluster=%s | error=%s",
                attempt,
                max_retries,
                cluster_id,
                str(error)
            )

            if attempt == max_retries:
                raise

            delay = min(
                60,
                retry_delay * (2 ** (attempt - 1))
            )

            time.sleep(delay + random.uniform(0, 1))


def main():
    config = load_configuration()

    input_file = resolve_path(
        config.get(
            "input_csv",
            "Cluster_Data/cluster_data.csv"
        )
    )

    output_dir = resolve_path(
        config.get(
            "output_directory",
            "Cluster_Data/labeling"
        )
    )

    summary_file = resolve_path(
        config.get(
            "summary_file",
            "Cluster_Data/summary.json"
        )
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logging(output_dir)

    logger.info("=" * 75)
    logger.info("GROQ NEWS CLUSTER LABELING")
    logger.info("=" * 75)

    if not input_file.is_file():
        raise FileNotFoundError(
            f"Cluster dataset not found: {input_file}"
        )

    dataframe = pd.read_csv(
        input_file,
        low_memory=False
    )

    if dataframe.empty:
        raise ValueError("Cluster dataset is empty.")

    cluster_columns = discover_cluster_columns(
        dataframe,
        config.get("cluster_columns", [])
    )

    if not cluster_columns:
        raise ValueError(
            "No cluster ID columns were found in cluster_data.csv."
        )

    logger.info(
        "Cluster columns discovered: %s",
        len(cluster_columns)
    )

    title_column = find_column(
        dataframe,
        config.get(
            "title_columns",
            ["title", "article_title", "headline"]
        )
    )

    summary_column = find_column(
        dataframe,
        config.get(
            "summary_columns",
            ["summary", "article_summary", "generated_summary"]
        )
    )

    if title_column is None:
        raise ValueError("No article title column found.")

    if summary_column is None:
        raise ValueError("No article summary column found.")

    categories = config.get("categories", [])

    if not categories:
        raise ValueError("No broad categories configured.")

    client = create_groq_client(config)

    logger.info("Title column: %s", title_column)
    logger.info("Summary column: %s", summary_column)
    logger.info("Groq model: %s", config.get("model"))

    checkpoint_file = output_dir / config.get(
        "checkpoint_file",
        "broad_category_checkpoint.json"
    )

    checkpoint = load_checkpoint(
        checkpoint_file,
        config.get("resume", True)
    )

    logger.info(
        "Checkpoint entries loaded: %s",
        len(checkpoint)
    )

    representative_count = int(
        config.get("representative_articles", 5)
    )

    random_seed = int(config.get("random_seed", 42))

    max_title_chars = int(config.get("max_title_chars", 400))
    max_summary_chars = int(config.get("max_summary_chars", 1200))

    exclude_noise = bool(config.get("exclude_noise", True))
    noise_label = config.get("noise_label", -1)

    labels = []
    review_rows = []
    errors = []

    discovered_clusters = 0
    eligible_clusters = 0
    skipped_noise_clusters = 0
    skipped_empty_clusters = 0
    skipped_checkpoint_errors = 0

    for cluster_column in cluster_columns:
        representation, algorithm = get_cluster_metadata(
            cluster_column
        )

        logger.info("=" * 75)
        logger.info(
            "LABELING | representation=%s | algorithm=%s",
            representation,
            algorithm
        )

        valid_data = dataframe[
            dataframe[cluster_column].notna()
        ].copy()

        if valid_data.empty:
            logger.warning(
                "No assignments in %s",
                cluster_column
            )
            continue

        grouped = valid_data.groupby(
            cluster_column,
            sort=True,
            dropna=True
        )

        group_count = len(grouped)
        discovered_clusters += group_count

        logger.info(
            "Clusters discovered: %s | assigned articles: %s",
            group_count,
            len(valid_data)
        )

        for group_number, (cluster_id, group_data) in enumerate(
            grouped,
            start=1
        ):
            normalized_id = normalize_cluster_id(cluster_id)

            if (
                exclude_noise
                and is_noise_cluster(cluster_id, noise_label)
            ):
                skipped_noise_clusters += 1
                logger.info(
                    "Noise skipped | column=%s | cluster=%s",
                    cluster_column,
                    normalized_id
                )
                continue

            eligible_clusters += 1

            group_key = json.dumps(
                [cluster_column, normalized_id],
                ensure_ascii=False
            )

            logger.info(
                "Cluster %s/%s | id=%s | articles=%s",
                group_number,
                group_count,
                normalized_id,
                len(group_data)
            )

            try:
                if group_key in checkpoint:
                    try:
                        result = validate_response(
                            checkpoint[group_key],
                            categories,
                            config
                        )

                        logger.info(
                            "Checkpoint reused | cluster=%s",
                            normalized_id
                        )

                    except Exception as checkpoint_error:
                        skipped_checkpoint_errors += 1

                        logger.warning(
                            "Invalid checkpoint entry; regenerating | "
                            "cluster=%s | error=%s",
                            normalized_id,
                            checkpoint_error
                        )

                        del checkpoint[group_key]
                        result = None

                else:
                    result = None

                if result is None:
                    articles = select_representative_articles(
                        group_data=group_data,
                        title_column=title_column,
                        summary_column=summary_column,
                        count=representative_count,
                        random_seed=random_seed,
                        max_title_chars=max_title_chars,
                        max_summary_chars=max_summary_chars
                    )

                    result = generate_cluster_label(
                        client=client,
                        config=config,
                        articles=articles,
                        categories=categories,
                        representation=representation,
                        algorithm=algorithm,
                        cluster_id=normalized_id,
                        logger=logger
                    )

                    checkpoint[group_key] = result

                    save_json_atomic(
                        checkpoint,
                        checkpoint_file
                    )

                review_required = bool(
                    result["manual_review_required"]
                )

                record = {
                    "cluster_column": cluster_column,
                    "representation": representation,
                    "algorithm": algorithm,
                    "cluster_id": normalized_id,
                    "broad_category": result["category"],
                    "category_description": result["description"],
                    "key_topics": result["key_topics"],
                    "label_confidence": result["confidence"],
                    "manual_review_required": review_required,
                    "manual_review_status": (
                        "PENDING" if review_required else "NOT_REQUIRED"
                    ),
                    "article_count": int(len(group_data)),
                    "representative_count": min(
                        representative_count,
                        len(group_data)
                    ),
                    "model": config.get("model"),
                    "labeled_at_utc": datetime.now(
                        timezone.utc
                    ).isoformat()
                }

                labels.append(record)

                review_articles = select_representative_articles(
                    group_data=group_data,
                    title_column=title_column,
                    summary_column=summary_column,
                    count=representative_count,
                    random_seed=random_seed,
                    max_title_chars=max_title_chars,
                    max_summary_chars=max_summary_chars
                )

                for article in review_articles:
                    review_rows.append({
                        "cluster_column": cluster_column,
                        "representation": representation,
                        "algorithm": algorithm,
                        "cluster_id": normalized_id,
                        "broad_category": result["category"],
                        "category_description": result["description"],
                        "key_topics": " | ".join(result["key_topics"]),
                        "label_confidence": result["confidence"],
                        "manual_review_required": review_required,
                        "manual_review_status": "PENDING",
                        "article_title": article["title"],
                        "article_summary": article["summary"]
                    })

                logger.info(
                    "LABEL SUCCESS | cluster=%s | category=%s | "
                    "confidence=%.3f | manual_review=%s",
                    normalized_id,
                    result["category"],
                    result["confidence"],
                    review_required
                )

            except Exception as error:
                logger.exception(
                    "LABEL FAILED | column=%s | cluster=%s",
                    cluster_column,
                    normalized_id
                )

                errors.append({
                    "cluster_column": cluster_column,
                    "representation": representation,
                    "algorithm": algorithm,
                    "cluster_id": normalized_id,
                    "article_count": int(len(group_data)),
                    "error": str(error)
                })

    # --------------------------------------------------------
    # SAVE LABEL FILES
    # --------------------------------------------------------

    labels_df = pd.DataFrame(labels)
    review_df = pd.DataFrame(review_rows)
    errors_df = pd.DataFrame(errors)

    labels_file = output_dir / "cluster_labels.csv"
    review_file = output_dir / "cluster_label_review.csv"
    errors_file = output_dir / "labeling_errors.csv"

    save_dataframe_atomic(labels_df, labels_file)
    save_dataframe_atomic(review_df, review_file)
    save_dataframe_atomic(errors_df, errors_file)

    # --------------------------------------------------------
    # UPDATE ORIGINAL CLUSTER DATA
    # --------------------------------------------------------

    if config.get("update_cluster_data", True):
        label_lookup = {
            (record["cluster_column"], record["cluster_id"]): record
            for record in labels
        }

        for cluster_column in cluster_columns:
            suffix = safe_column_name(
                cluster_column.removesuffix("_cluster_id")
            )

            category_col = f"{suffix}_broad_category"
            description_col = f"{suffix}_category_description"
            topics_col = f"{suffix}_key_topics"
            confidence_col = f"{suffix}_label_confidence"
            review_col = f"{suffix}_manual_review_required"

            category_values = []
            description_values = []
            topics_values = []
            confidence_values = []
            review_values = []

            for cluster_id in dataframe[cluster_column]:
                normalized_id = normalize_cluster_id(cluster_id)

                record = label_lookup.get(
                    (cluster_column, normalized_id)
                )

                if record is None:
                    category_values.append(None)
                    description_values.append(None)
                    topics_values.append(None)
                    confidence_values.append(None)
                    review_values.append(None)
                else:
                    category_values.append(record["broad_category"])
                    description_values.append(record["category_description"])
                    topics_values.append(" | ".join(record["key_topics"]))
                    confidence_values.append(record["label_confidence"])
                    review_values.append(record["manual_review_required"])

            dataframe[category_col] = category_values
            dataframe[description_col] = description_values
            dataframe[topics_col] = topics_values
            dataframe[confidence_col] = confidence_values
            dataframe[review_col] = review_values

        save_dataframe_atomic(dataframe, input_file)

        logger.info(
            "Cluster dataset updated: %s",
            input_file
        )

    # --------------------------------------------------------
    # LABELING SUMMARY
    # --------------------------------------------------------

    category_counts = {}

    for record in labels:
        category = record["broad_category"]
        category_counts[category] = (
            category_counts.get(category, 0) + 1
        )

    low_confidence_count = sum(
        bool(record["manual_review_required"])
        for record in labels
    )

    labeling_summary = {
        "status": (
            "completed"
            if not errors
            else "completed_with_errors"
        ),
        "model": config.get("model"),
        "total_cluster_columns": len(cluster_columns),
        "total_discovered_clusters": discovered_clusters,
        "eligible_clusters": eligible_clusters,
        "skipped_noise_clusters": skipped_noise_clusters,
        "skipped_empty_clusters": skipped_empty_clusters,
        "invalid_checkpoint_entries_regenerated": skipped_checkpoint_errors,
        "successfully_labeled_clusters": len(labels),
        "failed_clusters": len(errors),
        "low_confidence_clusters": low_confidence_count,
        "manual_review_required": low_confidence_count,
        "total_review_articles": len(review_rows),
        "category_distribution": category_counts,
        "cluster_columns": cluster_columns,
        "completed_at_utc": datetime.now(
            timezone.utc
        ).isoformat()
    }

    if config.get("update_summary", True):
        if summary_file.exists():
            try:
                with open(summary_file, "r", encoding="utf-8") as file:
                    summary = json.load(file)
            except (json.JSONDecodeError, OSError):
                summary = {}
        else:
            summary = {}

        if not isinstance(summary, dict):
            summary = {}

        summary["labeling"] = labeling_summary

        save_json_atomic(summary, summary_file)

    logger.info("=" * 75)
    logger.info("CLUSTER LABELING FINISHED")
    logger.info(
        "Discovered clusters: %s",
        discovered_clusters
    )
    logger.info(
        "Eligible clusters: %s",
        eligible_clusters
    )
    logger.info(
        "Noise clusters skipped: %s",
        skipped_noise_clusters
    )
    logger.info(
        "Successfully labeled: %s",
        len(labels)
    )
    logger.info(
        "Failed clusters: %s",
        len(errors)
    )
    logger.info(
        "Low-confidence/manual review: %s",
        low_confidence_count
    )
    logger.info("=" * 75)


if __name__ == "__main__":
    main()
