
import json
import logging
import random
from pathlib import Path

import numpy as np
import pandas as pd


def load_config(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def setup_logging(base_dir, config):
    log_path = base_dir / config["logging"]["log_file"]
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=getattr(
            logging,
            config["logging"].get("level", "INFO").upper()
        ),
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler()
        ],
        force=True
    )

    return logging.getLogger("CLUSTERING")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def save_json(data, path):
    path = Path(path)
    ensure_dir(path.parent)

    temp_path = path.with_suffix(path.suffix + ".tmp")

    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
            default=str
        )

    temp_path.replace(path)


def normalize_matrix(matrix):
    from sklearn.preprocessing import normalize

    matrix = np.asarray(matrix, dtype=np.float32)

    return normalize(
        matrix,
        norm="l2",
        axis=1,
        copy=True
    ).astype(np.float32, copy=False)


def normalize_article_ids(series, source_name):
    if series.isna().any():
        raise ValueError(
            f"{source_name} has missing article_id values."
        )

    ids = series.astype(str).str.strip()

    invalid = (
        ids.eq("")
        | ids.str.lower().isin(["nan", "none", "null"])
    )

    if invalid.any():
        raise ValueError(
            f"{source_name} has {int(invalid.sum())} invalid article IDs."
        )

    duplicated = ids.duplicated(keep=False)

    if duplicated.any():
        raise ValueError(
            f"{source_name} has duplicate article IDs. "
            f"Examples: {ids[duplicated].head(5).tolist()}"
        )

    return ids


def validate_matrix(matrix, name, expected_rows):
    if matrix.ndim != 2:
        raise ValueError(
            f"{name} must be 2D; received {matrix.shape}."
        )

    if matrix.shape[0] != expected_rows:
        raise ValueError(
            f"{name} row mismatch: {matrix.shape[0]} != {expected_rows}."
        )

    if matrix.shape[1] < 1:
        raise ValueError(f"{name} has zero features.")

    for start in range(0, expected_rows, 8192):
        batch = np.asarray(
            matrix[start:start + 8192],
            dtype=np.float32
        )

        if not np.isfinite(batch).all():
            raise ValueError(
                f"{name} contains NaN or infinite values "
                f"near row {start}."
            )

    return matrix


def load_features(config, base_dir, logger):
    paths = config["paths"]

    processed_path = base_dir / paths["processed_data"]
    index_path = base_dir / paths["feature_index"]
    tfidf_path = base_dir / paths["tfidf_features"]
    semantic_path = base_dir / paths["semantic_features"]

    for name, path in {
        "Processed dataset": processed_path,
        "Feature index": index_path,
        "TF-IDF features": tfidf_path,
        "Semantic features": semantic_path
    }.items():
        if not path.is_file():
            raise FileNotFoundError(
                f"{name} not found: {path}"
            )

    logger.info("Reading processed dataset.")
    data = pd.read_csv(processed_path, low_memory=False)

    logger.info("Reading feature index.")
    index = pd.read_csv(index_path, low_memory=False)

    logger.info("Loading feature matrices.")
    tfidf = np.load(
        tfidf_path,
        mmap_mode="r",
        allow_pickle=False
    )

    semantic = np.load(
        semantic_path,
        mmap_mode="r",
        allow_pickle=False
    )

    if "article_id" not in data.columns:
        raise ValueError("processed_data.csv lacks article_id.")

    if "article_id" not in index.columns:
        raise ValueError("feature_index.csv lacks article_id.")

    if data.empty or index.empty:
        raise ValueError("Input dataset or feature index is empty.")

    validate_matrix(tfidf, "TF-IDF", len(index))
    validate_matrix(semantic, "Semantic", len(index))

    data_ids = normalize_article_ids(
        data["article_id"],
        "processed_data.csv"
    )

    index_ids = normalize_article_ids(
        index["article_id"],
        "feature_index.csv"
    )

    lookup = pd.Series(
        np.arange(len(data), dtype=np.int64),
        index=data_ids.to_numpy()
    )

    positions = index_ids.map(lookup)

    if positions.isna().any():
        missing = index_ids[positions.isna()].head(10).tolist()
        raise ValueError(
            f"{int(positions.isna().sum())} feature_index IDs "
            f"are missing from processed_data.csv: {missing}"
        )

    positions = positions.to_numpy(dtype=np.int64)

    data = (
        data.iloc[positions]
        .copy()
        .reset_index(drop=True)
    )

    index = index.reset_index(drop=True)

    if not np.array_equal(
        data["article_id"].astype(str).str.strip().to_numpy(),
        index["article_id"].astype(str).str.strip().to_numpy()
    ):
        raise RuntimeError("Article ID alignment verification failed.")

    if not (
        len(data)
        == len(index)
        == tfidf.shape[0]
        == semantic.shape[0]
    ):
        raise RuntimeError("Final feature row counts do not match.")

    logger.info(
        "Alignment verified | rows=%s | tfidf=%s | semantic=%s",
        len(data),
        tfidf.shape,
        semantic.shape
    )

    logger.info(
        "Processed rows excluded because they lack feature vectors: %s",
        len(data_ids) - len(index_ids)
    )

    return data, index, tfidf, semantic


def build_representation(name, tfidf, semantic, config):
    settings = config["features"]

    if name == "tfidf_only":
        matrix = np.asarray(tfidf, dtype=np.float32).copy()

    elif name == "semantic_only":
        matrix = np.asarray(semantic, dtype=np.float32).copy()

    elif name == "hybrid":
        tw = float(settings["hybrid_tfidf_weight"])
        sw = float(settings["hybrid_semantic_weight"])

        if tw < 0 or sw < 0 or tw + sw <= 0:
            raise ValueError("Invalid hybrid feature weights.")

        matrix = np.concatenate(
            [
                np.asarray(semantic, dtype=np.float32) * np.sqrt(sw),
                np.asarray(tfidf, dtype=np.float32) * np.sqrt(tw)
            ],
            axis=1
        )

    else:
        raise ValueError(f"Unknown representation: {name}")

    if settings.get("normalize", True):
        matrix = normalize_matrix(matrix)

    if not np.isfinite(matrix).all():
        raise ValueError(
            f"{name} representation contains non-finite values."
        )

    return matrix.astype(np.float32, copy=False)


def reduce_dimensions(
    matrix,
    components,
    batch_size,
    seed,
    logger
):
    from sklearn.decomposition import IncrementalPCA

    rows, columns = matrix.shape

    if rows < 3 or columns < 2:
        raise ValueError("Insufficient rows or columns for PCA.")

    components = min(
        int(components),
        columns,
        rows - 1
    )

    if components < 1:
        raise ValueError("PCA components must be positive.")

    batch_size = max(int(batch_size), components)
    batch_size = min(batch_size, rows)

    logger.info(
        "PCA starting | rows=%s | input_features=%s | components=%s",
        rows, columns, components
    )

    pca = IncrementalPCA(
        n_components=components,
        batch_size=batch_size
    )

    start = 0

    while start < rows:
        end = min(start + batch_size, rows)

        remaining = rows - end

        if 0 < remaining < components:
            end = rows

        batch = np.asarray(
            matrix[start:end],
            dtype=np.float32
        )

        if len(batch) < components:
            raise ValueError("PCA batch is smaller than component count.")

        pca.partial_fit(batch)
        start = end

    output = np.empty(
        (rows, components),
        dtype=np.float32
    )

    for start in range(0, rows, batch_size):
        end = min(start + batch_size, rows)

        output[start:end] = pca.transform(
            np.asarray(matrix[start:end], dtype=np.float32)
        )

    logger.info(
        "PCA completed | shape=%s | explained_variance=%.5f",
        output.shape,
        float(pca.explained_variance_ratio_.sum())
    )

    return output, pca
