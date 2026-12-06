
import json
import logging
from decimal import Decimal, InvalidOperation
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = ROOT / "Preprocessing" / "config.json"

DEFAULT_CONFIG = {
    "data_splitting": {
        "input_data": "Processed_Data/processed_data.csv",
        "cluster_data": "Cluster_Data/cluster_data.csv",
        "cluster_labels": "Cluster_Data/labeling/cluster_labels.csv",
        "output_dir": "Train-Test_Data",

        "cluster_column": "hybrid_hierarchical_cluster_id",
        "article_id_column": "article_id",
        "cluster_id_column": "cluster_id",
        "label_column": "broad_category",

        "train_ratio": 0.70,
        "validation_ratio": 0.15,
        "test_ratio": 0.15,

        "random_state": 42,
        "stratified": True,
        "minimum_class_samples": 5
    }
}


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("data_splitting")


# ============================================================
# CONFIGURATION
# ============================================================

def load_config():

    if not CONFIG_FILE.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {CONFIG_FILE}"
        )

    with open(CONFIG_FILE, "r", encoding="utf-8") as file:
        project_config = json.load(file)

    if "data_splitting" not in project_config:
        raise KeyError(
            "Missing 'data_splitting' section in Preprocessing/config.json"
        )

    config = DEFAULT_CONFIG["data_splitting"].copy()
    config.update(project_config["data_splitting"])

    path_keys = [
        "input_data",
        "cluster_data",
        "cluster_labels",
        "output_dir"
    ]

    for key in path_keys:

        path = Path(config[key])

        if not path.is_absolute():
            path = ROOT / path

        config[key] = path.resolve()

    return config


# ============================================================
# CONFIGURATION VALIDATION
# ============================================================

def validate_config(config):

    train_ratio = float(config["train_ratio"])
    val_ratio = float(config["validation_ratio"])
    test_ratio = float(config["test_ratio"])

    ratios = [
        train_ratio,
        val_ratio,
        test_ratio
    ]

    if any(r <= 0 or r >= 1 for r in ratios):
        raise ValueError(
            "Train, validation and test ratios must be between 0 and 1."
        )

    if abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError(
            f"Split ratios must sum to 1. Current sum: {sum(ratios)}"
        )

    if int(config["minimum_class_samples"]) < 2:
        raise ValueError(
            "minimum_class_samples must be at least 2."
        )

    required_columns = [
        "cluster_column",
        "article_id_column",
        "cluster_id_column",
        "label_column"
    ]

    for key in required_columns:

        if not str(config[key]).strip():
            raise ValueError(
                f"Configuration value '{key}' cannot be empty."
            )

    for key in [
        "input_data",
        "cluster_data",
        "cluster_labels"
    ]:

        if not config[key].is_file():
            raise FileNotFoundError(
                f"Required input file not found: {config[key]}"
            )


# ============================================================
# ID NORMALIZATION
# ============================================================

def normalize_article_id(value):

    if pd.isna(value):
        return None

    normalized = str(value).strip()

    if not normalized:
        return None

    return normalized


def normalize_cluster_id(value):

    if pd.isna(value):
        return None

    normalized = str(value).strip()

    if not normalized:
        return None

    try:

        number = Decimal(normalized)

        if number.is_finite():
            normalized = format(number.normalize(), "f")

    except (InvalidOperation, ValueError):
        pass

    return normalized


# ============================================================
# CSV LOADING
# ============================================================

def load_input_files(config):

    logger.info("Loading processed articles...")

    articles = pd.read_csv(
        config["input_data"],
        low_memory=False
    )

    logger.info("Loading cluster assignments...")

    clusters = pd.read_csv(
        config["cluster_data"],
        low_memory=False
    )

    logger.info("Loading cluster labels...")

    labels = pd.read_csv(
        config["cluster_labels"],
        low_memory=False
    )

    logger.info(
        "Loaded %s processed articles, %s cluster assignments "
        "and %s cluster label records.",
        len(articles),
        len(clusters),
        len(labels)
    )

    return articles, clusters, labels


# ============================================================
# COLUMN VALIDATION
# ============================================================

def validate_columns(articles, clusters, labels, config):

    article_id = config["article_id_column"]
    cluster_column = config["cluster_column"]
    cluster_id = config["cluster_id_column"]
    label_column = config["label_column"]

    required = {

        "processed articles": (
            articles,
            [article_id]
        ),

        "cluster assignments": (
            clusters,
            [article_id, cluster_column]
        ),

        "cluster labels": (
            labels,
            ["cluster_column", cluster_id, label_column]
        )
    }

    for dataset_name, (data, columns) in required.items():

        missing = [
            column
            for column in columns
            if column not in data.columns
        ]

        if missing:
            raise ValueError(
                f"{dataset_name} is missing required columns: {missing}"
            )


# ============================================================
# ARTICLE ID VALIDATION
# ============================================================

def add_article_keys(articles, clusters, article_id_column):

    articles = articles.copy()
    clusters = clusters.copy()

    articles["__article_key"] = (
        articles[article_id_column].map(normalize_article_id)
    )

    clusters["__article_key"] = (
        clusters[article_id_column].map(normalize_article_id)
    )

    if articles["__article_key"].isna().any():

        count = int(
            articles["__article_key"].isna().sum()
        )

        raise ValueError(
            f"Processed data contains {count} missing article IDs."
        )

    if clusters["__article_key"].isna().any():

        count = int(
            clusters["__article_key"].isna().sum()
        )

        raise ValueError(
            f"Cluster data contains {count} missing article IDs."
        )

    duplicate_articles = articles[
        articles["__article_key"].duplicated(keep=False)
    ]

    if not duplicate_articles.empty:

        examples = (
            duplicate_articles[article_id_column]
            .head(10)
            .tolist()
        )

        raise ValueError(
            "Duplicate article IDs found in processed data. "
            f"Examples: {examples}"
        )

    duplicate_clusters = clusters[
        clusters["__article_key"].duplicated(keep=False)
    ]

    if not duplicate_clusters.empty:

        examples = (
            duplicate_clusters[article_id_column]
            .head(10)
            .tolist()
        )

        raise ValueError(
            "Multiple cluster assignments found for the same article. "
            f"Examples: {examples}"
        )

    return articles, clusters


# ============================================================
# SELECT CLUSTER LABELS
# ============================================================

def prepare_cluster_labels(labels, config):

    cluster_column = config["cluster_column"]
    cluster_id_column = config["cluster_id_column"]
    label_column = config["label_column"]

    labels = labels.copy()

    selected = labels[
        labels["cluster_column"]
        .astype("string")
        .str.strip()
        .eq(cluster_column)
        .fillna(False)
    ].copy()

    if selected.empty:

        raise ValueError(
            f"No labels found for clustering method: {cluster_column}"
        )

    selected["__cluster_key"] = (
        selected[cluster_id_column].map(normalize_cluster_id)
    )

    selected["__category"] = (
        selected[label_column]
        .astype("string")
        .str.strip()
    )

    if selected["__cluster_key"].isna().any():

        raise ValueError(
            "Selected cluster labels contain missing cluster IDs."
        )

    invalid_categories = (
        selected["__category"].isna()
        | selected["__category"].eq("")
    )

    if invalid_categories.any():

        raise ValueError(
            "Cluster labels contain missing or empty categories."
        )

    duplicates = selected[
        selected["__cluster_key"].duplicated(keep=False)
    ]

    if not duplicates.empty:

        examples = (
            duplicates[cluster_id_column]
            .head(10)
            .tolist()
        )

        raise ValueError(
            "Duplicate cluster IDs found in selected labels. "
            f"Examples: {examples}"
        )

    selected = selected[
        ["__cluster_key", "__category"]
    ].copy()

    logger.info(
        "Selected %s cluster labels for %s.",
        len(selected),
        cluster_column
    )

    logger.info(
        "Discovered %s broad categories.",
        selected["__category"].nunique()
    )

    logger.info(
        "Cluster category distribution:\n%s",
        selected["__category"].value_counts().to_string()
    )

    return selected


# ============================================================
# CREATE LABELED DATASET
# ============================================================

def create_labeled_dataset(
    articles,
    clusters,
    labels,
    config
):

    article_id = config["article_id_column"]
    cluster_column = config["cluster_column"]
    label_column = config["label_column"]

    articles, clusters = add_article_keys(
        articles,
        clusters,
        article_id
    )

    # --------------------------------------------------------
    # Validate cluster IDs
    # --------------------------------------------------------

    assignments = clusters[
        ["__article_key", cluster_column]
    ].copy()

    assignments["__cluster_key"] = (
        assignments[cluster_column].map(normalize_cluster_id)
    )

    if assignments["__cluster_key"].isna().any():

        count = int(
            assignments["__cluster_key"].isna().sum()
        )

        raise ValueError(
            f"{count} cluster assignments contain missing cluster IDs."
        )

    # --------------------------------------------------------
    # Identify articles without cluster assignments
    # --------------------------------------------------------

    article_ids = set(
        articles["__article_key"]
    )

    assignment_ids = set(
        assignments["__article_key"]
    )

    extra_assignments = assignment_ids - article_ids

    if extra_assignments:

        raise ValueError(
            f"{len(extra_assignments)} extra article IDs exist in "
            "cluster data. Examples: "
            f"{list(extra_assignments)[:10]}"
        )

    missing_assignments = article_ids - assignment_ids

    logger.info(
        "Articles without cluster assignments: %s",
        len(missing_assignments)
    )

    # Keep unclustered articles separately for audit.
    excluded_articles = articles[
        articles["__article_key"].isin(missing_assignments)
    ].copy()

    excluded_articles["exclusion_reason"] = (
        "No cluster assignment available"
    )

    # Only articles having valid cluster assignments proceed.
    eligible_articles = articles[
        articles["__article_key"].isin(assignment_ids)
    ].copy()

    if eligible_articles.empty:

        raise ValueError(
            "No articles have valid cluster assignments."
        )

    if len(eligible_articles) + len(excluded_articles) != len(articles):

        raise RuntimeError(
            "Article accounting mismatch while separating "
            "clustered and unclustered articles."
        )

    logger.info(
        "Articles eligible for supervised learning: %s",
        len(eligible_articles)
    )

    logger.info(
        "Articles excluded due to missing clustering: %s",
        len(excluded_articles)
    )

    # --------------------------------------------------------
    # Prepare selected cluster labels
    # --------------------------------------------------------

    selected_labels = prepare_cluster_labels(
        labels,
        config
    )

    # --------------------------------------------------------
    # Match articles with cluster assignments
    # --------------------------------------------------------

    merged = eligible_articles.merge(
        assignments[
            ["__article_key", "__cluster_key"]
        ],
        on="__article_key",
        how="left",
        validate="one_to_one",
        indicator="__assignment_status"
    )

    if not merged["__assignment_status"].eq("both").all():

        raise RuntimeError(
            "Unexpected failure while matching eligible articles "
            "with cluster assignments."
        )

    merged.drop(
        columns=["__assignment_status"],
        inplace=True
    )

    # --------------------------------------------------------
    # Match cluster IDs with broad categories
    # --------------------------------------------------------

    merged = merged.merge(
        selected_labels,
        on="__cluster_key",
        how="left",
        validate="many_to_one",
        indicator="__label_status"
    )

    unmatched = merged["__label_status"].ne("both")

    if unmatched.any():

        unmatched_clusters = (
            merged.loc[unmatched, cluster_column]
            .drop_duplicates()
            .head(20)
            .tolist()
        )

        raise ValueError(
            f"{int(unmatched.sum())} clustered articles have no "
            f"corresponding category label. "
            f"Cluster examples: {unmatched_clusters}"
        )

    merged.drop(
        columns=[
            "__article_key",
            "__cluster_key",
            "__label_status"
        ],
        inplace=True
    )

    # Do not use an existing category column from processed data.
    if label_column in merged.columns:
        merged.drop(columns=[label_column], inplace=True)

    merged[label_column] = merged.pop("__category")

    # --------------------------------------------------------
    # Final validation
    # --------------------------------------------------------

    if len(merged) != len(eligible_articles):

        raise RuntimeError(
            "Article count changed while creating labeled dataset."
        )

    if merged[label_column].isna().any():

        raise ValueError(
            "Final labeled dataset contains missing category labels."
        )

    if merged[label_column].astype(str).str.strip().eq("").any():

        raise ValueError(
            "Final labeled dataset contains empty category labels."
        )

    logger.info(
        "Final labeled dataset created: %s articles.",
        len(merged)
    )

    return merged, excluded_articles


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

def get_class_distribution(data, label_column):

    counts = (
        data[label_column]
        .value_counts()
        .sort_index()
    )

    return {
        str(category): int(count)
        for category, count in counts.items()
    }


# ============================================================
# STRATIFIED SPLITTING
# ============================================================

def split_dataset(data, config):

    label_column = config["label_column"]

    train_ratio = float(config["train_ratio"])
    val_ratio = float(config["validation_ratio"])
    test_ratio = float(config["test_ratio"])

    random_state = int(config["random_state"])
    stratified = bool(config["stratified"])

    y = data[label_column]

    stratify_first = None

    if stratified:

        class_counts = y.value_counts()

        minimum = int(
            config["minimum_class_samples"]
        )

        insufficient = class_counts[
            class_counts < minimum
        ]

        if not insufficient.empty:

            raise ValueError(
                "Some categories do not have enough articles "
                "for stratified splitting. "
                f"Minimum required: {minimum}. "
                f"Insufficient categories: {insufficient.to_dict()}"
            )

        stratify_first = y

    logger.info(
        "Starting first split: training %.0f%%, temporary %.0f%%.",
        train_ratio * 100,
        (val_ratio + test_ratio) * 100
    )

    try:

        # ----------------------------------------------------
        # First split: train and temporary
        # ----------------------------------------------------

        train_data, temporary_data = train_test_split(
            data,
            test_size=(val_ratio + test_ratio),
            random_state=random_state,
            stratify=stratify_first
        )

        # ----------------------------------------------------
        # Second split: validation and test
        # ----------------------------------------------------

        relative_test_size = (
            test_ratio / (val_ratio + test_ratio)
        )

        stratify_second = (
            temporary_data[label_column]
            if stratified
            else None
        )

        val_data, test_data = train_test_split(
            temporary_data,
            test_size=relative_test_size,
            random_state=random_state,
            stratify=stratify_second
        )

    except ValueError as error:

        raise ValueError(
            "Dataset could not be split using the requested "
            "ratios and stratification. Check class distribution "
            "and split sizes. Original error: "
            f"{error}"
        ) from error

    train_data = train_data.reset_index(drop=True)
    val_data = val_data.reset_index(drop=True)
    test_data = test_data.reset_index(drop=True)

    logger.info(
        "Splitting completed. Train: %s | Validation: %s | Test: %s",
        len(train_data),
        len(val_data),
        len(test_data)
    )

    return train_data, val_data, test_data


# ============================================================
# SPLIT VALIDATION
# ============================================================

def validate_splits(
    original,
    train_data,
    val_data,
    test_data,
    config
):

    article_id = config["article_id_column"]

    total = (
        len(train_data)
        + len(val_data)
        + len(test_data)
    )

    if total != len(original):

        raise RuntimeError(
            f"Article count mismatch. Original labeled: {len(original)}, "
            f"split total: {total}"
        )

    if any(
        data.empty
        for data in [train_data, val_data, test_data]
    ):

        raise RuntimeError(
            "One or more output splits are empty."
        )

    train_ids = set(
        train_data[article_id].map(normalize_article_id)
    )

    val_ids = set(
        val_data[article_id].map(normalize_article_id)
    )

    test_ids = set(
        test_data[article_id].map(normalize_article_id)
    )

    # Check overlap between splits.
    if train_ids & val_ids:

        raise RuntimeError(
            "Article ID overlap detected between train and validation."
        )

    if train_ids & test_ids:

        raise RuntimeError(
            "Article ID overlap detected between train and test."
        )

    if val_ids & test_ids:

        raise RuntimeError(
            "Article ID overlap detected between validation and test."
        )

    # Check that all labeled articles are present.
    combined_ids = train_ids | val_ids | test_ids

    original_ids = set(
        original[article_id].map(normalize_article_id)
    )

    if combined_ids != original_ids:

        raise RuntimeError(
            "Some labeled articles are missing or unexpected articles "
            "exist in final splits."
        )

    # Check category presence in all splits.
    if config["stratified"]:

        original_classes = set(
            original[config["label_column"]].unique()
        )

        for split_name, split_data in [
            ("train", train_data),
            ("validation", val_data),
            ("test", test_data)
        ]:

            split_classes = set(
                split_data[config["label_column"]].unique()
            )

            missing_classes = original_classes - split_classes

            if missing_classes:

                raise RuntimeError(
                    f"{split_name} split is missing categories: "
                    f"{sorted(missing_classes)}"
                )

    logger.info(
        "All split validation checks passed."
    )


# ============================================================
# SUMMARY REPORT
# ============================================================

def create_summary(
    all_articles,
    labeled_data,
    excluded_articles,
    train_data,
    val_data,
    test_data,
    config
):

    label_column = config["label_column"]

    splits = {
        "train": train_data,
        "validation": val_data,
        "test": test_data
    }

    split_details = {}

    for name, data in splits.items():

        split_details[name] = {

            "article_count": int(len(data)),

            "percentage_of_labeled_articles": round(
                len(data) / len(labeled_data) * 100,
                2
            ),

            "percentage_of_all_processed_articles": round(
                len(data) / len(all_articles) * 100,
                2
            ),

            "class_distribution": get_class_distribution(
                data,
                label_column
            )
        }

    summary = {

        "status": "success",

        "dataset_accounting": {

            "total_processed_articles": int(len(all_articles)),

            "articles_with_cluster_assignments": int(
                len(labeled_data)
            ),

            "articles_excluded": int(
                len(excluded_articles)
            ),

            "final_labeled_articles": int(
                len(labeled_data)
            ),

            "accounting_valid": (
                len(labeled_data) + len(excluded_articles)
                == len(all_articles)
            )
        },

        "exclusion_details": {

            "reason": "No cluster assignment available",

            "excluded_article_count": int(
                len(excluded_articles)
            ),

            "excluded_percentage": round(
                len(excluded_articles) / len(all_articles) * 100,
                2
            )
        },

        "split_configuration": {

            "cluster_column": config["cluster_column"],

            "train_ratio": float(config["train_ratio"]),

            "validation_ratio": float(config["validation_ratio"]),

            "test_ratio": float(config["test_ratio"]),

            "random_state": int(config["random_state"]),

            "stratified": bool(config["stratified"]),

            "minimum_class_samples": int(
                config["minimum_class_samples"]
            )
        },

        "actual_split_counts": {

            "train": int(len(train_data)),

            "validation": int(len(val_data)),

            "test": int(len(test_data))
        },

        "overall_class_distribution": get_class_distribution(
            labeled_data,
            label_column
        ),

        "class_distribution": {

            name: details["class_distribution"]

            for name, details in split_details.items()
        },

        "splits": split_details,

        "balancing": {

            "applied": False,

            "note": (
                "No class balancing was applied during splitting. "
                "If required, balancing should be applied only "
                "to the training dataset after splitting."
            )
        },

        "output_files": {

            "train": "train.csv",

            "validation": "val.csv",

            "test": "test.csv",

            "excluded": "excluded_unclustered.csv",

            "summary": "summary.json"
        }
    }

    return summary


# ============================================================
# SAVE OUTPUTS
# ============================================================

def save_outputs(
    train_data,
    val_data,
    test_data,
    excluded_articles,
    summary,
    output_dir
):

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_files = {

        "train": output_dir / "train.csv",

        "validation": output_dir / "val.csv",

        "test": output_dir / "test.csv",

        "excluded": output_dir / "excluded_unclustered.csv",

        "summary": output_dir / "summary.json"
    }

    temporary_files = {

        key: Path(str(path) + ".tmp")

        for key, path in output_files.items()
    }

    try:

        # Save training dataset.
        train_data.to_csv(
            temporary_files["train"],
            index=False,
            encoding="utf-8"
        )

        # Save validation dataset.
        val_data.to_csv(
            temporary_files["validation"],
            index=False,
            encoding="utf-8"
        )

        # Save testing dataset.
        test_data.to_csv(
            temporary_files["test"],
            index=False,
            encoding="utf-8"
        )

        # Save articles excluded from supervised learning.
        excluded_articles.to_csv(
            temporary_files["excluded"],
            index=False,
            encoding="utf-8"
        )

        # Save summary report.
        with open(
            temporary_files["summary"],
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                summary,
                file,
                indent=4,
                ensure_ascii=False
            )

        # Replace final outputs after successful writes.
        for key in output_files:

            temporary_files[key].replace(
                output_files[key]
            )

    except Exception:

        for path in temporary_files.values():

            if path.exists():
                path.unlink()

        raise

    logger.info(
        "All output files saved successfully."
    )

    for name, path in output_files.items():

        logger.info(
            "%s: %s",
            name,
            path
        )


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    logger.info("=" * 65)
    logger.info("STARTING DATA SPLITTING PIPELINE")
    logger.info("=" * 65)

    # --------------------------------------------------------
    # Load and validate configuration
    # --------------------------------------------------------

    config = load_config()

    validate_config(config)

    # --------------------------------------------------------
    # Load input files
    # --------------------------------------------------------

    articles, clusters, labels = load_input_files(config)

    validate_columns(
        articles,
        clusters,
        labels,
        config
    )

    # --------------------------------------------------------
    # Create labeled dataset and excluded dataset
    # --------------------------------------------------------

    logger.info(
        "Creating supervised learning dataset..."
    )

    labeled_data, excluded_articles = create_labeled_dataset(
        articles,
        clusters,
        labels,
        config
    )

    logger.info(
        "Labeled articles: %s",
        len(labeled_data)
    )

    logger.info(
        "Excluded articles: %s",
        len(excluded_articles)
    )

    # --------------------------------------------------------
    # Display class distribution
    # --------------------------------------------------------

    logger.info(
        "Overall class distribution:\n%s",
        labeled_data[
            config["label_column"]
        ].value_counts().to_string()
    )

    # --------------------------------------------------------
    # Train / validation / test split
    # --------------------------------------------------------

    logger.info(
        "Starting train/validation/test splitting..."
    )

    train_data, val_data, test_data = split_dataset(
        labeled_data,
        config
    )

    # --------------------------------------------------------
    # Validate splits
    # --------------------------------------------------------

    validate_splits(
        labeled_data,
        train_data,
        val_data,
        test_data,
        config
    )

    # --------------------------------------------------------
    # Create summary report
    # --------------------------------------------------------

    summary = create_summary(
        all_articles=articles,
        labeled_data=labeled_data,
        excluded_articles=excluded_articles,
        train_data=train_data,
        val_data=val_data,
        test_data=test_data,
        config=config
    )

    # --------------------------------------------------------
    # Save outputs
    # --------------------------------------------------------

    save_outputs(
        train_data=train_data,
        val_data=val_data,
        test_data=test_data,
        excluded_articles=excluded_articles,
        summary=summary,
        output_dir=config["output_dir"]
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    logger.info("=" * 65)
    logger.info("DATA SPLITTING COMPLETED SUCCESSFULLY")
    logger.info("=" * 65)

    logger.info(
        "Total processed articles: %s",
        len(articles)
    )

    logger.info(
        "Labeled articles: %s",
        len(labeled_data)
    )

    logger.info(
        "Excluded articles: %s",
        len(excluded_articles)
    )

    logger.info(
        "Training articles: %s",
        len(train_data)
    )

    logger.info(
        "Validation articles: %s",
        len(val_data)
    )

    logger.info(
        "Testing articles: %s",
        len(test_data)
    )

    logger.info("=" * 65)


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except Exception as error:

        logger.exception(
            "DATA SPLITTING PIPELINE FAILED: %s",
            error
        )

        raise
