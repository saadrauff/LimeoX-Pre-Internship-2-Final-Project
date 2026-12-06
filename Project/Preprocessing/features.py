
import os
import re
import json
import html
import hashlib
import logging
from copy import deepcopy
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sentence_transformers import SentenceTransformer


# ============================================================
# PATHS
# ============================================================

PREPROCESSING_DIR = Path(__file__).resolve().parent
BASE_DIR = PREPROCESSING_DIR.parent

# Prefer root config.json; fall back to Preprocessing/config.json.
ROOT_CONFIG_FILE = BASE_DIR / "config.json"
LOCAL_CONFIG_FILE = PREPROCESSING_DIR / "config.json"

CONFIG_FILE = (
    ROOT_CONFIG_FILE
    if ROOT_CONFIG_FILE.exists()
    else LOCAL_CONFIG_FILE
)


# ============================================================
# DEFAULT CONFIGURATION
# ============================================================

DEFAULTS = {
    "input_file": "Processed_Data/processed_data.csv",
    "processed_output": "Processed_Data/processed_data.csv",

    "report_file": "Processed_Data/summary.json",
    "preprocessing_report_file": "Preprocessing/summary.json",

    "index_output": "Processed_Data/feature_index.csv",

    "tfidf_title_output": (
        "Processed_Data/features/tfidf_title_features.npz"
    ),
    "tfidf_summary_output": (
        "Processed_Data/features/tfidf_summary_features.npz"
    ),
    "tfidf_combined_output": (
        "Processed_Data/features/tfidf_combined_features.npz"
    ),

    "tfidf_svd_output": (
        "Processed_Data/features/tfidf_svd_features.npy"
    ),

    "semantic_title_output": (
        "Processed_Data/features/semantic_title_embeddings.npy"
    ),
    "semantic_summary_output": (
        "Processed_Data/features/semantic_summary_embeddings.npy"
    ),
    "semantic_output": (
        "Processed_Data/features/semantic_embeddings.npy"
    ),

    "checkpoint_file": (
        "Preprocessing/.feature_checkpoint.json"
    ),
    "manifest_file": (
        "Processed_Data/features/feature_manifest.json"
    ),

    "title_column": "title",
    "summary_column": "summary",
    "id_column": "article_id",

    "tfidf": {
        "max_features": 20000,
        "ngram_range": [1, 2],
        "min_df": 2,
        "max_df": 0.98,
        "stop_words": "english",
        "sublinear_tf": True,
        "use_idf": True,
        "smooth_idf": True,
        "dtype": "float32"
    },

    "svd": {
        "enabled": True,
        "n_components": 100,
        "n_iter": 7,
        "random_state": 42
    },

    "semantic": {
        "enabled": True,
        "model_name": "sentence-transformers/all-MiniLM-L6-v2",
        "embedding_dimension": 384,
        "max_sequence_length": 256,
        "batch_size": 64,
        "title_weight": 2.0,
        "summary_weight": 1.0,
        "normalize_embeddings": True,
        "device": "auto"
    },

    "processing": {
        "exclude_empty_summaries": True,
        "update_processed_csv": True,
        "resume_enabled": True,
        "overwrite_existing": False,
        "random_seed": 42
    }
}


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("FeatureEngineering")


# ============================================================
# CONFIGURATION
# ============================================================

def deep_merge(default, custom):
    result = deepcopy(default)

    for key, value in custom.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value

    return result


def load_config():
    global CONFIG_FILE

    if not CONFIG_FILE.exists():
        raise FileNotFoundError(
            "Configuration file not found. Checked:\n"
            f"{ROOT_CONFIG_FILE}\n"
            f"{LOCAL_CONFIG_FILE}"
        )

    with open(CONFIG_FILE, "r", encoding="utf-8") as file:
        root_config = json.load(file)

    custom = root_config.get("feature_engineering", {})

    if not isinstance(custom, dict):
        raise ValueError(
            "'feature_engineering' must be a JSON object."
        )

    config = deep_merge(DEFAULTS, custom)

    required_sections = [
        "tfidf",
        "svd",
        "semantic",
        "processing"
    ]

    for section in required_sections:
        if not isinstance(config.get(section), dict):
            raise ValueError(
                f"Invalid or missing configuration section: {section}"
            )

    logger.info("Configuration loaded: %s", CONFIG_FILE)

    return config


def resolve_path(value):
    path = Path(value)

    if not path.is_absolute():
        path = BASE_DIR / path

    return path


# ============================================================
# JSON UTILITIES
# ============================================================

def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = path.with_name(path.name + ".tmp")

    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
            default=str
        )

    os.replace(temp_path, path)


def update_report(path, section, data):
    existing = {}

    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as file:
                existing = json.load(file)

            if not isinstance(existing, dict):
                existing = {}

        except (OSError, json.JSONDecodeError):
            logger.warning(
                "Could not read existing report: %s",
                path
            )

    existing[section] = data
    save_json(path, existing)


# ============================================================
# COLUMN DETECTION
# ============================================================

def detect_column(df, configured, alternatives):
    lookup = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    configured_key = str(configured).strip().lower()

    if configured_key in lookup:
        return lookup[configured_key]

    for candidate in alternatives:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    raise ValueError(
        f"Column not found: {configured}. "
        f"Available columns: {list(df.columns)}"
    )


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(value):
    if value is None:
        return ""

    text = str(value)

    if text.lower().strip() in {
        "nan", "none", "null", "n/a", "na"
    }:
        return ""

    text = html.unescape(text)

    text = re.sub(
        r"<script\b[^>]*>.*?</script>",
        " ",
        text,
        flags=re.IGNORECASE | re.DOTALL
    )

    text = re.sub(
        r"<style\b[^>]*>.*?</style>",
        " ",
        text,
        flags=re.IGNORECASE | re.DOTALL
    )

    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset(config):
    input_path = resolve_path(config["input_file"])

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {input_path}"
        )

    logger.info("Loading summarized dataset: %s", input_path)

    original_df = pd.read_csv(
        input_path,
        keep_default_na=False,
        low_memory=False
    )

    original_count = len(original_df)

    if original_count == 0:
        raise ValueError("Input dataset is empty.")

    title_col = detect_column(
        original_df,
        config["title_column"],
        ["Title", "headline", "Headline", "article_title"]
    )

    summary_col = detect_column(
        original_df,
        config["summary_column"],
        [
            "Summary",
            "article_summary",
            "generated_summary",
            "summarized_text"
        ]
    )

    try:
        id_col = detect_column(
            original_df,
            config["id_column"],
            ["id", "ID", "url", "URL", "article_url"]
        )
    except ValueError:
        id_col = None

    original_df["_feature_original_row"] = np.arange(
        original_count,
        dtype=np.int64
    )

    summaries = original_df[summary_col].map(normalize_text)

    if config["processing"]["exclude_empty_summaries"]:
        valid_mask = summaries.ne("")
    else:
        valid_mask = pd.Series(
            True,
            index=original_df.index
        )

    valid_df = original_df.loc[valid_mask].copy()

    if valid_df.empty:
        raise ValueError(
            "No records with valid summaries were found."
        )

    valid_df["_feature_title"] = (
        valid_df[title_col].map(normalize_text)
    )

    valid_df["_feature_summary"] = (
        valid_df[summary_col].map(normalize_text)
    )

    # Use summary when the title is empty.
    empty_title = valid_df["_feature_title"].eq("")

    valid_df.loc[
        empty_title,
        "_feature_title"
    ] = valid_df.loc[
        empty_title,
        "_feature_summary"
    ]

    if id_col is None:
        valid_df["_feature_article_id"] = (
            "article_"
            + valid_df["_feature_original_row"].astype(str)
        )

        id_col = "_feature_article_id"

    else:
        missing_ids = (
            valid_df[id_col]
            .astype(str)
            .str.strip()
            .eq("")
        )

        valid_df.loc[missing_ids, id_col] = (
            "article_"
            + valid_df.loc[
                missing_ids,
                "_feature_original_row"
            ].astype(str)
        )

    if valid_df[id_col].astype(str).duplicated().any():
        logger.warning(
            "Duplicate article IDs found. Original row indexes "
            "will be retained for traceability."
        )

    titles = valid_df["_feature_title"].tolist()
    summary_texts = valid_df["_feature_summary"].tolist()

    combined_texts = [
        f"{title}. {summary}"
        for title, summary in zip(titles, summary_texts)
    ]

    logger.info("Total input records: %s", original_count)
    logger.info("Valid summaries: %s", len(valid_df))
    logger.info(
        "Excluded records: %s",
        original_count - len(valid_df)
    )

    return (
        original_df,
        valid_df,
        titles,
        summary_texts,
        combined_texts,
        title_col,
        summary_col,
        id_col
    )


# ============================================================
# RUN SIGNATURE
# ============================================================

def make_signature(input_path, config):
    stat = input_path.stat()

    signature_data = {
        "input_path": str(input_path.resolve()),
        "input_size": stat.st_size,
        "input_mtime_ns": stat.st_mtime_ns,
        "tfidf": config["tfidf"],
        "svd": config["svd"],
        "semantic": config["semantic"],
        "title_column": config["title_column"],
        "summary_column": config["summary_column"],
        "exclude_empty_summaries": (
            config["processing"]["exclude_empty_summaries"]
        )
    }

    encoded = json.dumps(
        signature_data,
        sort_keys=True
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


# ============================================================
# EXISTING OUTPUT CHECK
# ============================================================

def check_existing_outputs(paths, processing):
    """
    processing is already the nested processing dictionary.
    Do not access processing['processing'] here.
    """

    existing = [
        path for path in paths
        if path.exists()
    ]

    if existing and not processing["overwrite_existing"]:
        raise FileExistsError(
            "Existing feature outputs were found. "
            "Set feature_engineering.processing.overwrite_existing "
            "to true to regenerate them."
        )

    if existing:
        logger.info(
            "Found %s existing output files. Overwrite is enabled.",
            len(existing)
        )


# ============================================================
# TF-IDF
# ============================================================

def generate_tfidf(texts, settings, output_path, label):
    logger.info("=" * 60)
    logger.info("TF-IDF: %s", label)
    logger.info("=" * 60)

    vectorizer = TfidfVectorizer(
        max_features=int(settings["max_features"]),
        ngram_range=tuple(settings["ngram_range"]),
        min_df=settings["min_df"],
        max_df=settings["max_df"],
        stop_words=settings["stop_words"],
        sublinear_tf=settings["sublinear_tf"],
        use_idf=settings["use_idf"],
        smooth_idf=settings["smooth_idf"],
        dtype=np.float32
    )

    try:
        matrix = vectorizer.fit_transform(texts)
    except ValueError as error:
        raise ValueError(
            f"TF-IDF failed for '{label}'. Check the text data, "
            "min_df, max_df and stop_words settings. "
            f"Original error: {error}"
        ) from error

    matrix = matrix.astype(np.float32)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_path = output_path.with_name(
        output_path.stem + ".tmp.npz"
    )

    sp.save_npz(
        temp_path,
        matrix,
        compressed=True
    )

    os.replace(temp_path, output_path)

    logger.info("Output: %s", output_path)
    logger.info("Shape: %s", matrix.shape)
    logger.info(
        "Vocabulary size: %s",
        len(vectorizer.vocabulary_)
    )

    return matrix, {
        "shape": list(matrix.shape),
        "vocabulary_size": len(vectorizer.vocabulary_),
        "nnz": int(matrix.nnz),
        "output": str(output_path)
    }


# ============================================================
# DIMENSIONALITY REDUCTION
# ============================================================

def generate_svd(matrix, settings, output_path):
    if not settings["enabled"]:
        logger.info("SVD disabled.")
        return None

    logger.info("=" * 60)
    logger.info("TRUNCATED SVD")
    logger.info("=" * 60)

    n_samples, n_features = matrix.shape

    components = min(
        int(settings["n_components"]),
        n_features - 1,
        n_samples - 1
    )

    if components < 2:
        logger.warning(
            "Not enough samples/features for SVD. "
            "SVD output will not be generated."
        )
        return None

    svd = TruncatedSVD(
        n_components=components,
        n_iter=int(settings["n_iter"]),
        random_state=int(settings["random_state"]),
        algorithm="randomized"
    )

    reduced = svd.fit_transform(matrix).astype(np.float32)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_path = output_path.with_name(
        output_path.stem + ".tmp.npy"
    )

    np.save(temp_path, reduced)
    os.replace(temp_path, output_path)

    explained = float(
        svd.explained_variance_ratio_.sum()
    )

    logger.info("SVD shape: %s", reduced.shape)
    logger.info(
        "Explained variance: %.4f%%",
        explained * 100
    )

    return {
        "components": int(components),
        "explained_variance_ratio": explained,
        "explained_variance_percentage": round(
            explained * 100,
            4
        ),
        "shape": list(reduced.shape),
        "output": str(output_path)
    }


# ============================================================
# SEMANTIC MODEL
# ============================================================

def load_semantic_model(settings):
    device = settings["device"]

    if device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    logger.info("Loading semantic model...")
    logger.info("Model: %s", settings["model_name"])
    logger.info("Device: %s", device)

    model = SentenceTransformer(
        settings["model_name"],
        device=device
    )

    model.max_seq_length = int(
        settings["max_sequence_length"]
    )

    return model, device


# ============================================================
# SEMANTIC EMBEDDINGS
# ============================================================

def generate_semantic_embeddings(
    titles,
    summaries,
    settings,
    processing,
    signature,
    title_output,
    summary_output,
    combined_output,
    checkpoint_path
):
    total = len(titles)
    dimension = int(settings["embedding_dimension"])
    batch_size = int(settings["batch_size"])

    if total == 0:
        raise ValueError(
            "No records available for semantic embeddings."
        )

    if batch_size < 1:
        raise ValueError("Semantic batch_size must be at least 1.")

    if dimension < 1:
        raise ValueError(
            "Embedding dimension must be greater than zero."
        )

    title_partial = title_output.with_name(
        title_output.stem + ".partial.npy"
    )

    summary_partial = summary_output.with_name(
        summary_output.stem + ".partial.npy"
    )

    combined_partial = combined_output.with_name(
        combined_output.stem + ".partial.npy"
    )

    partial_paths = [
        title_partial,
        summary_partial,
        combined_partial
    ]

    output_paths = [
        title_output,
        summary_output,
        combined_output
    ]

    start_index = 0

    # --------------------------------------------------------
    # RESUME CHECK
    # --------------------------------------------------------

    if (
        processing["resume_enabled"]
        and checkpoint_path.exists()
        and all(path.exists() for path in partial_paths)
    ):
        try:
            with open(
                checkpoint_path,
                "r",
                encoding="utf-8"
            ) as file:
                checkpoint = json.load(file)

            if checkpoint.get("signature") == signature:
                expected_shape = (total, dimension)

                arrays_valid = all(
                    np.load(
                        path,
                        mmap_mode="r"
                    ).shape == expected_shape
                    for path in partial_paths
                )

                if arrays_valid:
                    start_index = min(
                        int(checkpoint.get("next_index", 0)),
                        total
                    )

                    logger.info(
                        "Resuming semantic embeddings at %s/%s",
                        start_index,
                        total
                    )

        except Exception as error:
            logger.warning(
                "Could not resume semantic embeddings: %s",
                error
            )

            start_index = 0

    # --------------------------------------------------------
    # CREATE OR REOPEN MEMMAP ARRAYS
    # --------------------------------------------------------

    if start_index == 0:
        for path in partial_paths:
            if path.exists():
                path.unlink()

        title_embeddings = np.lib.format.open_memmap(
            title_partial,
            mode="w+",
            dtype=np.float32,
            shape=(total, dimension)
        )

        summary_embeddings = np.lib.format.open_memmap(
            summary_partial,
            mode="w+",
            dtype=np.float32,
            shape=(total, dimension)
        )

        combined_embeddings = np.lib.format.open_memmap(
            combined_partial,
            mode="w+",
            dtype=np.float32,
            shape=(total, dimension)
        )

    else:
        title_embeddings = np.lib.format.open_memmap(
            title_partial,
            mode="r+"
        )

        summary_embeddings = np.lib.format.open_memmap(
            summary_partial,
            mode="r+"
        )

        combined_embeddings = np.lib.format.open_memmap(
            combined_partial,
            mode="r+"
        )

    save_json(
        checkpoint_path,
        {
            "signature": signature,
            "next_index": start_index,
            "total": total
        }
    )

    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    model, device = load_semantic_model(settings)

    title_weight = float(settings["title_weight"])
    summary_weight = float(settings["summary_weight"])

    normalize = bool(settings["normalize_embeddings"])

    if title_weight < 0 or summary_weight < 0:
        raise ValueError(
            "Semantic weights cannot be negative."
        )

    if title_weight + summary_weight == 0:
        raise ValueError(
            "At least one semantic weight must be positive."
        )

    # --------------------------------------------------------
    # BATCH PROCESSING
    # --------------------------------------------------------

    logger.info("Generating semantic representations...")

    for start in range(start_index, total, batch_size):
        end = min(start + batch_size, total)

        title_vectors = model.encode(
            titles[start:end],
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
            show_progress_bar=False
        )

        summary_vectors = model.encode(
            summaries[start:end],
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
            show_progress_bar=False
        )

        title_vectors = np.asarray(
            title_vectors,
            dtype=np.float32
        )

        summary_vectors = np.asarray(
            summary_vectors,
            dtype=np.float32
        )

        expected_batch_shape = (end - start, dimension)

        if title_vectors.shape != expected_batch_shape:
            raise ValueError(
                "Unexpected title embedding shape: "
                f"{title_vectors.shape}; expected "
                f"{expected_batch_shape}"
            )

        if summary_vectors.shape != expected_batch_shape:
            raise ValueError(
                "Unexpected summary embedding shape: "
                f"{summary_vectors.shape}; expected "
                f"{expected_batch_shape}"
            )

        combined = (
            title_weight * title_vectors
            + summary_weight * summary_vectors
        ) / (title_weight + summary_weight)

        if normalize:
            norms = np.linalg.norm(
                combined,
                axis=1,
                keepdims=True
            )

            combined = combined / np.maximum(
                norms,
                1e-12
            )

        title_embeddings[start:end] = title_vectors
        summary_embeddings[start:end] = summary_vectors
        combined_embeddings[start:end] = combined.astype(
            np.float32
        )

        title_embeddings.flush()
        summary_embeddings.flush()
        combined_embeddings.flush()

        # Save checkpoint after arrays are flushed.
        save_json(
            checkpoint_path,
            {
                "signature": signature,
                "next_index": end,
                "total": total,
                "completed_percentage": round(
                    end / total * 100,
                    2
                ),
                "updated_at": datetime.now(
                    timezone.utc
                ).isoformat()
            }
        )

        logger.info(
            "Semantic embeddings: %s/%s (%.2f%%)",
            end,
            total,
            end / total * 100
        )

    # --------------------------------------------------------
    # FINALIZE
    # --------------------------------------------------------

    title_embeddings.flush()
    summary_embeddings.flush()
    combined_embeddings.flush()

    del title_embeddings
    del summary_embeddings
    del combined_embeddings

    for partial, final in zip(
        partial_paths,
        output_paths
    ):
        final.parent.mkdir(
            parents=True,
            exist_ok=True
        )
        os.replace(partial, final)

    logger.info("All semantic embeddings saved.")

    return {
        "device": device,
        "dimension": dimension,
        "title_output": str(title_output),
        "summary_output": str(summary_output),
        "combined_output": str(combined_output),
        "shape": [total, dimension]
    }


# ============================================================
# FEATURE INDEX
# ============================================================

def save_feature_index(valid_df, id_col, output_path):
    index_df = pd.DataFrame({
        "feature_index": np.arange(
            len(valid_df),
            dtype=np.int64
        ),

        "article_id": (
            valid_df[id_col].astype(str).values
        ),

        "original_row_index": (
            valid_df["_feature_original_row"].values
        )
    })

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_path = output_path.with_name(
        output_path.stem + ".tmp.csv"
    )

    index_df.to_csv(
        temp_path,
        index=False,
        encoding="utf-8"
    )

    os.replace(temp_path, output_path)

    return index_df


# ============================================================
# UPDATE PROCESSED DATASET
# ============================================================

def update_processed_dataset(
    original_df,
    valid_df,
    output_path
):
    result = original_df.copy()

    result["feature_index"] = -1
    result["feature_status"] = "excluded_no_valid_summary"

    result.loc[
        valid_df.index,
        "feature_index"
    ] = np.arange(
        len(valid_df),
        dtype=np.int64
    )

    result.loc[
        valid_df.index,
        "feature_status"
    ] = "completed"

    result["feature_reference"] = np.where(
        result["feature_index"] >= 0,
        "feature_index",
        ""
    )

    result = result.drop(
        columns=["_feature_original_row"],
        errors="ignore"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_path = output_path.with_name(
        output_path.stem + ".tmp.csv"
    )

    result.to_csv(
        temp_path,
        index=False,
        encoding="utf-8"
    )

    os.replace(temp_path, output_path)

    logger.info(
        "Processed CSV updated: %s",
        output_path
    )


# ============================================================
# VALIDATION
# ============================================================

def validate_outputs(
    total,
    tfidf_paths,
    svd_path,
    semantic_paths,
    index_path,
    dimension,
    svd_enabled
):
    logger.info("=" * 60)
    logger.info("VALIDATING OUTPUTS")
    logger.info("=" * 60)

    tfidf_results = {}

    for label, path in tfidf_paths.items():
        if not path.exists():
            raise FileNotFoundError(
                f"TF-IDF output missing: {path}"
            )

        matrix = sp.load_npz(path)

        if matrix.shape[0] != total:
            raise ValueError(
                f"{label} TF-IDF row count mismatch."
            )

        if not np.isfinite(matrix.data).all():
            raise ValueError(
                f"{label} TF-IDF contains invalid values."
            )

        tfidf_results[label] = list(matrix.shape)

    semantic_results = {}

    for label, path in semantic_paths.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Semantic output missing: {path}"
            )

        array = np.load(
            path,
            mmap_mode="r"
        )

        if array.shape != (total, dimension):
            raise ValueError(
                f"{label} embedding shape mismatch: "
                f"{array.shape}"
            )

        if not np.isfinite(array).all():
            raise ValueError(
                f"{label} embeddings contain invalid values."
            )

        semantic_results[label] = list(array.shape)

    if not index_path.exists():
        raise FileNotFoundError(
            f"Feature index missing: {index_path}"
        )

    index = pd.read_csv(index_path)

    if len(index) != total:
        raise ValueError(
            "Feature index row count mismatch."
        )

    if index["feature_index"].duplicated().any():
        raise ValueError(
            "Duplicate feature indexes found."
        )

    if svd_enabled:
        if not svd_path.exists():
            raise FileNotFoundError(
                "SVD output is missing."
            )

        reduced = np.load(
            svd_path,
            mmap_mode="r"
        )

        if reduced.shape[0] != total:
            raise ValueError(
                "SVD row count mismatch."
            )

        if not np.isfinite(reduced).all():
            raise ValueError(
                "Invalid SVD values."
            )

    logger.info("All validations passed.")

    return {
        "tfidf_shapes": tfidf_results,
        "semantic_shapes": semantic_results,
        "index_rows": len(index)
    }


# ============================================================
# MAIN
# ============================================================

def main():
    started_at = datetime.now(timezone.utc)

    logger.info("=" * 70)
    logger.info("NEWS ARTICLE FEATURE ENGINEERING")
    logger.info("=" * 70)

    config = load_config()

    processing = config["processing"]
    tfidf_settings = config["tfidf"]
    svd_settings = config["svd"]
    semantic_settings = config["semantic"]

    input_path = resolve_path(config["input_file"])
    processed_output = resolve_path(config["processed_output"])

    report_path = resolve_path(config["report_file"])
    preprocessing_report = resolve_path(
        config["preprocessing_report_file"]
    )

    index_path = resolve_path(config["index_output"])
    manifest_path = resolve_path(config["manifest_file"])
    checkpoint_path = resolve_path(config["checkpoint_file"])

    tfidf_paths = {
        "title": resolve_path(config["tfidf_title_output"]),
        "summary": resolve_path(config["tfidf_summary_output"]),
        "combined": resolve_path(config["tfidf_combined_output"])
    }

    svd_path = resolve_path(config["tfidf_svd_output"])

    semantic_paths = {
        "title": resolve_path(config["semantic_title_output"]),
        "summary": resolve_path(config["semantic_summary_output"]),
        "combined": resolve_path(config["semantic_output"])
    }

    all_output_paths = (
        list(tfidf_paths.values())
        + [svd_path]
        + list(semantic_paths.values())
        + [index_path]
    )

    if semantic_settings["enabled"] is False:
        all_output_paths = (
            list(tfidf_paths.values())
            + [svd_path, index_path]
        )

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {input_path}"
        )

    signature = make_signature(
        input_path,
        config
    )

    # --------------------------------------------------------
    # EXISTING OUTPUT CHECK
    # --------------------------------------------------------

    check_existing_outputs(
        all_output_paths,
        processing
    )

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    (
        original_df,
        valid_df,
        titles,
        summaries,
        combined_texts,
        title_col,
        summary_col,
        id_col
    ) = load_dataset(config)

    total_input = len(original_df)
    total_valid = len(valid_df)
    total_excluded = total_input - total_valid

    # --------------------------------------------------------
    # TF-IDF: THREE REPRESENTATIONS
    # --------------------------------------------------------

    logger.info("Generating TF-IDF representations.")

    title_tfidf, title_tfidf_info = generate_tfidf(
        titles,
        tfidf_settings,
        tfidf_paths["title"],
        "TITLE ONLY"
    )

    summary_tfidf, summary_tfidf_info = generate_tfidf(
        summaries,
        tfidf_settings,
        tfidf_paths["summary"],
        "SUMMARY ONLY"
    )

    combined_tfidf, combined_tfidf_info = generate_tfidf(
        combined_texts,
        tfidf_settings,
        tfidf_paths["combined"],
        "TITLE + SUMMARY"
    )

    # --------------------------------------------------------
    # SVD ON COMBINED TF-IDF
    # --------------------------------------------------------

    svd_result = generate_svd(
        combined_tfidf,
        svd_settings,
        svd_path
    )

    # --------------------------------------------------------
    # SEMANTIC EMBEDDINGS
    # --------------------------------------------------------

    if semantic_settings["enabled"]:
        semantic_result = generate_semantic_embeddings(
            titles=titles,
            summaries=summaries,
            settings=semantic_settings,
            processing=processing,
            signature=signature,
            title_output=semantic_paths["title"],
            summary_output=semantic_paths["summary"],
            combined_output=semantic_paths["combined"],
            checkpoint_path=checkpoint_path
        )

    else:
        semantic_result = {
            "enabled": False,
            "message": (
                "Semantic embeddings disabled in configuration."
            )
        }

    # --------------------------------------------------------
    # FEATURE INDEX
    # --------------------------------------------------------

    index_df = save_feature_index(
        valid_df,
        id_col,
        index_path
    )

    # --------------------------------------------------------
    # UPDATE PROCESSED CSV
    # --------------------------------------------------------

    if processing["update_processed_csv"]:
        update_processed_dataset(
            original_df,
            valid_df,
            processed_output
        )

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    semantic_paths_for_validation = (
        semantic_paths
        if semantic_settings["enabled"]
        else {}
    )

    validation = validate_outputs(
        total=total_valid,
        tfidf_paths=tfidf_paths,
        svd_path=svd_path,
        semantic_paths=semantic_paths_for_validation,
        index_path=index_path,
        dimension=semantic_settings["embedding_dimension"],
        svd_enabled=svd_settings["enabled"]
    )

    # --------------------------------------------------------
    # FEATURE ENGINEERING REPORT
    # --------------------------------------------------------

    feature_summary = {
        "stage": "Feature Engineering",
        "status": "completed",

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "input_file": str(input_path),
        "processed_data_file": str(processed_output),
        "feature_index_file": str(index_path),

        "total_input_articles": total_input,
        "successfully_processed": total_valid,
        "excluded_articles": total_excluded,

        "input_columns": {
            "title": title_col,
            "summary": summary_col,
            "article_id": id_col
        },

        "text_preprocessing": {
            "html_entities_decoded": True,
            "html_tags_removed": True,
            "whitespace_normalized": True,
            "empty_titles_fallback_to_summary": True
        },

        "representations": {
            "tfidf": {
                "method": "TF-IDF",
                "settings": tfidf_settings,
                "title": title_tfidf_info,
                "summary": summary_tfidf_info,
                "combined": combined_tfidf_info
            },

            "tfidf_svd": {
                "enabled": svd_settings["enabled"],
                "output": str(svd_path),
                "results": svd_result
            },

            "semantic_embeddings": {
                "enabled": semantic_settings["enabled"],
                "model": semantic_settings["model_name"],
                "dimension": semantic_settings[
                    "embedding_dimension"
                ],
                "settings": semantic_settings,
                "results": semantic_result
            }
        },

        "feature_index": {
            "rows": len(index_df),
            "mapping": (
                "feature_index maps numerical feature rows "
                "to original article records."
            )
        },

        "validation": validation,

        "technical_decisions": [
            (
                "Title and summary are represented separately "
                "to allow independent comparison."
            ),
            (
                "Combined title and summary representations "
                "are generated for downstream clustering."
            ),
            (
                "TF-IDF captures statistical word importance "
                "and n-gram information."
            ),
            (
                "SentenceTransformer embeddings capture "
                "semantic relationships."
            ),
            (
                "Truncated SVD reduces the dimensionality "
                "of the combined TF-IDF representation."
            ),
            (
                "Numerical arrays are stored separately and "
                "referenced through feature_index."
            )
        ],

        "input_signature": signature,

        "elapsed_seconds": round(
            (
                datetime.now(timezone.utc) - started_at
            ).total_seconds(),
            2
        )
    }

    # --------------------------------------------------------
    # SAVE REPORTS
    # --------------------------------------------------------

    update_report(
        report_path,
        "feature_engineering",
        feature_summary
    )

    update_report(
        preprocessing_report,
        "feature_engineering",
        feature_summary
    )

    # --------------------------------------------------------
    # SAVE MANIFEST
    # --------------------------------------------------------

    save_json(
        manifest_path,
        {
            "signature": signature,
            "completed_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "total_articles": total_valid,
            "outputs": {
                "tfidf": {
                    key: str(value)
                    for key, value in tfidf_paths.items()
                },
                "svd": str(svd_path),
                "semantic": {
                    key: str(value)
                    for key, value in semantic_paths.items()
                },
                "index": str(index_path)
            }
        }
    )

    logger.info("=" * 70)
    logger.info("FEATURE ENGINEERING COMPLETED")
    logger.info("=" * 70)

    logger.info("Original records: %s", total_input)
    logger.info("Processed records: %s", total_valid)
    logger.info("Excluded records: %s", total_excluded)

    logger.info(
        "Title TF-IDF: %s",
        title_tfidf.shape
    )

    logger.info(
        "Summary TF-IDF: %s",
        summary_tfidf.shape
    )

    logger.info(
        "Combined TF-IDF: %s",
        combined_tfidf.shape
    )

    logger.info("SVD results: %s", svd_result)
    logger.info("Semantic results: %s", semantic_result)

    logger.info("Report: %s", report_path)
    logger.info("Feature index: %s", index_path)
    logger.info("Manifest: %s", manifest_path)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    try:
        main()

    except Exception:
        logger.exception(
            "Feature engineering failed."
        )
        raise
