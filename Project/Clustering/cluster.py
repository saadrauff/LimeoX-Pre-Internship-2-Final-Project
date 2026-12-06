
import heapq
from pathlib import Path

import joblib
import numpy as np

from sklearn.cluster import MiniBatchKMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA


class UnionFind:
    def __init__(self, size):
        self.parent = np.arange(size, dtype=np.int64)
        self.rank = np.zeros(size, dtype=np.int8)

    def find(self, value):
        value = int(value)

        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = int(self.parent[value])

        return value

    def union(self, first, second):
        first = self.find(first)
        second = self.find(second)

        if first == second:
            return

        if self.rank[first] < self.rank[second]:
            first, second = second, first

        self.parent[second] = first

        if self.rank[first] == self.rank[second]:
            self.rank[first] += 1


def run_kmeans(X, config, model_path, logger):
    settings = config["minibatch_kmeans"]

    n_clusters = min(
        int(settings["n_clusters"]),
        len(X)
    )

    if n_clusters < 2:
        raise ValueError("KMeans requires at least two rows.")

    model = MiniBatchKMeans(
        n_clusters=n_clusters,
        batch_size=int(settings["batch_size"]),
        max_iter=int(settings["max_iter"]),
        n_init=int(settings["n_init"]),
        reassignment_ratio=float(settings["reassignment_ratio"]),
        random_state=int(config["project"]["random_seed"])
    )

    logger.info(
        "KMeans starting | rows=%s | clusters=%s",
        len(X), n_clusters
    )

    labels = model.fit_predict(X).astype(np.int32)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path, compress=1)

    logger.info(
        "KMeans completed | actual_clusters=%s",
        len(np.unique(labels))
    )

    return labels


def estimate_epsilon_values(
    X,
    min_samples,
    quantiles,
    sample_size,
    seed,
    logger
):
    n = len(X)

    if n < min_samples:
        raise ValueError("Not enough samples for DBSCAN.")

    rng = np.random.default_rng(seed)

    indices = rng.choice(
        n,
        size=min(int(sample_size), n),
        replace=False
    )

    sample = np.asarray(X[indices], dtype=np.float32)

    nn = NearestNeighbors(
        n_neighbors=int(min_samples),
        metric="euclidean",
        algorithm="auto",
        n_jobs=-1
    )

    nn.fit(sample)

    distances, _ = nn.kneighbors(
        sample,
        return_distance=True
    )

    kth_distances = distances[:, -1]

    values = []

    for quantile in quantiles:
        if not 0 < float(quantile) < 1:
            raise ValueError(
                f"Invalid epsilon quantile: {quantile}"
            )

        value = float(np.quantile(kth_distances, quantile))

        if np.isfinite(value) and value > 0:
            values.append(value)

    values = sorted(set(round(value, 8) for value in values))

    if not values:
        raise ValueError("No valid epsilon candidates were estimated.")

    logger.info(
        "DBSCAN epsilon candidates | min_samples=%s | values=%s",
        min_samples, values
    )

    return values


def streaming_dbscan(
    X,
    eps,
    min_samples,
    batch_size,
    max_neighbors_per_point,
    logger
):
    n = len(X)

    if n == 0:
        return np.empty(0, dtype=np.int32)

    if eps <= 0 or min_samples < 1:
        raise ValueError("Invalid DBSCAN parameters.")

    batch_size = max(1, int(batch_size))

    nn = NearestNeighbors(
        radius=float(eps),
        metric="euclidean",
        algorithm="auto",
        n_jobs=-1
    )

    nn.fit(X)

    core = np.zeros(n, dtype=bool)

    logger.info(
        "DBSCAN starting | rows=%s | eps=%.8f | min_samples=%s",
        n, eps, min_samples
    )

    # PASS 1: identify core points.
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)

        neighborhoods = nn.radius_neighbors(
            X[start:end],
            return_distance=False
        )

        counts = np.fromiter(
            (len(row) for row in neighborhoods),
            dtype=np.int32,
            count=end - start
        )

        if max_neighbors_per_point:
            if np.any(counts > max_neighbors_per_point):
                raise RuntimeError(
                    "DBSCAN neighborhood safety limit exceeded. "
                    "This epsilon creates excessively dense neighborhoods. "
                    "Try a smaller epsilon candidate."
                )

        core[start:end] = counts >= min_samples

        if end == n or end % 10000 < batch_size:
            logger.info(
                "DBSCAN core detection: %s/%s | core=%s",
                end, n, int(core.sum())
            )

        del neighborhoods

    core_indices = np.flatnonzero(core)

    logger.info(
        "DBSCAN core points: %s/%s",
        len(core_indices), n
    )

    labels = np.full(n, -1, dtype=np.int32)

    if len(core_indices) == 0:
        return labels

    # PASS 2: connect core points using union-find.
    union_find = UnionFind(n)

    for start in range(0, len(core_indices), batch_size):
        rows = core_indices[start:start + batch_size]

        neighborhoods = nn.radius_neighbors(
            X[rows],
            return_distance=False
        )

        for row, adjacent in zip(rows, neighborhoods):
            adjacent = adjacent[
                core[adjacent] & (adjacent > row)
            ]

            for other in adjacent:
                union_find.union(row, other)

        if start == 0 or (start + batch_size) % 10000 < batch_size:
            logger.info(
                "DBSCAN connectivity: %s/%s",
                min(start + batch_size, len(core_indices)),
                len(core_indices)
            )

        del neighborhoods

    root_to_label = {}

    for row in core_indices:
        root = union_find.find(row)

        if root not in root_to_label:
            root_to_label[root] = len(root_to_label)

        labels[row] = root_to_label[root]

    # PASS 3: assign border points to nearest core point.
    border_indices = np.flatnonzero(~core)

    for start in range(0, len(border_indices), batch_size):
        rows = border_indices[start:start + batch_size]

        if len(rows) == 0:
            continue

        distances, neighbors = nn.radius_neighbors(
            X[rows],
            return_distance=True
        )

        for row, row_distances, row_neighbors in zip(
            rows, distances, neighbors
        ):
            core_mask = core[row_neighbors]

            if not np.any(core_mask):
                continue

            core_neighbors = row_neighbors[core_mask]
            core_distances = row_distances[core_mask]

            nearest = core_neighbors[
                int(np.argmin(core_distances))
            ]

            labels[row] = labels[nearest]

        if start == 0 or (start + batch_size) % 10000 < batch_size:
            logger.info(
                "DBSCAN border assignment: %s/%s",
                min(start + batch_size, len(border_indices)),
                len(border_indices)
            )

        del distances, neighbors

    cluster_count = len(np.unique(labels[labels != -1]))
    noise_count = int(np.sum(labels == -1))

    logger.info(
        "DBSCAN finished | clusters=%s | noise=%s | noise_pct=%.3f",
        cluster_count,
        noise_count,
        noise_count / n * 100
    )

    return labels


def run_dbscan_experiments(X, config, output_dir, logger):
    settings = config["dbscan"]
    seed = int(config["project"]["random_seed"])

    candidates = []

    for min_samples in settings["min_samples_values"]:
        eps_values = estimate_epsilon_values(
            X=X,
            min_samples=int(min_samples),
            quantiles=settings["epsilon_quantiles"],
            sample_size=settings["k_distance_sample_size"],
            seed=seed,
            logger=logger
        )

        for eps in eps_values:
            candidates.append((int(min_samples), float(eps)))

    max_experiments = int(settings["max_experiments"])
    candidates = candidates[:max_experiments]

    results = []

    for min_samples, eps in candidates:
        name = f"DBSCAN_min{min_samples}_eps{eps:.6f}"

        logger.info("Starting %s", name)

        try:
            labels = streaming_dbscan(
                X=X,
                eps=eps,
                min_samples=min_samples,
                batch_size=settings["query_batch_size"],
                max_neighbors_per_point=settings.get(
                    "max_neighbors_per_point", 20000
                ),
                logger=logger
            )

            stats = {
                "cluster_count": int(
                    len(np.unique(labels[labels != -1]))
                ),
                "noise_count": int(np.sum(labels == -1)),
                "noise_percentage": float(
                    np.mean(labels == -1) * 100
                )
            }

            min_clusters = int(
                settings.get("min_clusters_for_valid_result", 2)
            )

            max_noise = float(
                settings.get("max_noise_percentage", 99.0)
            )

            if stats["cluster_count"] < min_clusters:
                quality_status = "degenerate_single_cluster_or_no_clusters"
            elif stats["noise_percentage"] > max_noise:
                quality_status = "excessive_noise"
            else:
                quality_status = "candidate_clusters_found"

            model_path = (
                output_dir
                / "models"
                / f"{name}.joblib"
            )

            model_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            parameters = {
                "algorithm": "StreamingDBSCAN",
                "eps": float(eps),
                "min_samples": int(min_samples),
                "metric": "euclidean",
                "fit_rows": int(len(X)),
                **stats,
                "quality_status": quality_status
            }

            joblib.dump(
                {
                    "parameters": parameters,
                    "labels": labels
                },
                model_path,
                compress=1
            )

            results.append({
                "name": name,
                "labels": labels,
                "status": "completed",
                "quality_status": quality_status,
                "model_path": str(model_path),
                "error": None,
                "eps": float(eps),
                "min_samples": int(min_samples)
            })

        except Exception as exc:
            logger.exception("DBSCAN experiment failed: %s", name)

            results.append({
                "name": name,
                "labels": None,
                "status": "failed",
                "quality_status": "failed",
                "model_path": None,
                "error": str(exc),
                "eps": float(eps),
                "min_samples": int(min_samples)
            })

    return results


def ward_hierarchical_centers(centers, target_clusters, logger):
    centers = np.asarray(centers, dtype=np.float64)

    if centers.ndim != 2 or len(centers) == 0:
        raise ValueError("Ward requires a non-empty 2D center matrix.")

    n = len(centers)

    target_clusters = max(
        1,
        min(int(target_clusters), n)
    )

    if target_clusters == n:
        return np.arange(n, dtype=np.int32)

    max_nodes = 2 * n - 1

    centroids = np.zeros(
        (max_nodes, centers.shape[1]),
        dtype=np.float64
    )
    centroids[:n] = centers

    sizes = np.zeros(max_nodes, dtype=np.int64)
    sizes[:n] = 1

    active = np.zeros(max_nodes, dtype=bool)
    active[:n] = True

    parent = np.arange(max_nodes, dtype=np.int32)

    heap = []

    for i in range(n - 1):
        diff = centers[i + 1:n] - centers[i]
        other_sizes = sizes[i + 1:n]

        factors = (
            sizes[i] * other_sizes
        ) / (
            sizes[i] + other_sizes
        )

        squared = np.einsum("ij,ij->i", diff, diff)

        for offset, distance in enumerate(
            factors * squared,
            start=i + 1
        ):
            heap.append((float(distance), i, offset))

    heapq.heapify(heap)

    active_count = n
    next_node = n
    required_merges = n - target_clusters
    merges = 0

    logger.info(
        "Ward merging | centers=%s | target=%s",
        n, target_clusters
    )

    while active_count > target_clusters:
        while heap:
            distance, first, second = heapq.heappop(heap)

            if active[first] and active[second]:
                break
        else:
            raise RuntimeError("Ward heap exhausted unexpectedly.")

        new = next_node
        next_node += 1

        size_a = int(sizes[first])
        size_b = int(sizes[second])
        new_size = size_a + size_b

        centroids[new] = (
            centroids[first] * size_a
            + centroids[second] * size_b
        ) / new_size

        sizes[new] = new_size

        active[first] = False
        active[second] = False
        active[new] = True

        parent[first] = new
        parent[second] = new
        parent[new] = new

        active_count -= 1

        others = np.flatnonzero(active)
        others = others[others != new]

        if len(others):
            differences = centroids[others] - centroids[new]

            factors = (
                sizes[new] * sizes[others]
            ) / (
                sizes[new] + sizes[others]
            )

            squared = np.einsum(
                "ij,ij->i",
                differences,
                differences
            )

            for other, cost in zip(others, factors * squared):
                heapq.heappush(
                    heap,
                    (
                        float(cost),
                        int(min(new, other)),
                        int(max(new, other))
                    )
                )

        merges += 1

        if merges % 100 == 0 or active_count == target_clusters:
            logger.info(
                "Ward progress: %s/%s merges | remaining=%s",
                merges, required_merges, active_count
            )

    active_nodes = np.flatnonzero(active)

    node_to_label = {
        int(node): label
        for label, node in enumerate(active_nodes)
    }

    labels = np.empty(n, dtype=np.int32)

    for original in range(n):
        node = original

        while parent[node] != node:
            node = int(parent[node])

        labels[original] = node_to_label[node]

    if len(np.unique(labels)) != target_clusters:
        raise RuntimeError("Ward did not produce the requested cluster count.")

    return labels


def run_hierarchical(X, config, model_path, logger):
    settings = config["hierarchical"]
    n = len(X)

    if n < 2:
        raise ValueError("Hierarchical clustering needs at least two rows.")

    target = min(int(settings["n_clusters"]), n)
    micro_count = min(int(settings["micro_clusters"]), n)

    if micro_count < target:
        raise ValueError("micro_clusters must be >= n_clusters.")

    micro_model = MiniBatchKMeans(
        n_clusters=micro_count,
        batch_size=int(settings["micro_batch_size"]),
        max_iter=100,
        n_init=2,
        random_state=int(config["project"]["random_seed"])
    )

    logger.info(
        "Hierarchical micro-clustering | rows=%s | micro=%s",
        n, micro_count
    )

    micro_labels = micro_model.fit_predict(X).astype(np.int32)

    centers = np.asarray(
        micro_model.cluster_centers_,
        dtype=np.float64
    )

    center_labels = ward_hierarchical_centers(
        centers,
        target,
        logger
    )

    labels = center_labels[micro_labels].astype(np.int32)

    if len(labels) != n:
        raise RuntimeError("Hierarchical label count mismatch.")

    model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "algorithm": "ScalableWardHierarchical",
            "micro_model": micro_model,
            "micro_cluster_labels": center_labels,
            "fit_rows": n,
            "micro_clusters": micro_count,
            "final_clusters": target,
            "labels": labels
        },
        model_path,
        compress=1
    )

    logger.info(
        "Hierarchical completed | rows=%s | clusters=%s",
        n, len(np.unique(labels))
    )

    return labels


def save_cluster_plot(
    X,
    labels,
    title,
    output_path,
    config,
    logger
):
    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    settings = config["visualization"]
    n = len(X)

    if n < 2:
        logger.warning("Plot skipped: insufficient samples.")
        return

    rng = np.random.default_rng(
        int(config["project"]["random_seed"])
    )

    indices = rng.choice(
        n,
        size=min(int(settings["plot_sample_size"]), n),
        replace=False
    )

    sample_X = np.asarray(X[indices], dtype=np.float32)
    sample_labels = np.asarray(labels)[indices]

    coordinates = PCA(
        n_components=2,
        random_state=int(config["project"]["random_seed"])
    ).fit_transform(sample_X)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(
        figsize=tuple(settings["figure_size"])
    )

    for cluster_id in np.unique(sample_labels):
        mask = sample_labels == cluster_id

        name = "Noise" if cluster_id == -1 else f"Cluster {cluster_id}"

        ax.scatter(
            coordinates[mask, 0],
            coordinates[mask, 1],
            s=7,
            alpha=0.5,
            label=name
        )

    ax.set_title(title)
    ax.set_xlabel("PCA Component 1")
    ax.set_ylabel("PCA Component 2")

    if len(np.unique(sample_labels)) <= 20:
        ax.legend(
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
            fontsize=7
        )

    fig.tight_layout()
    fig.savefig(
        output_path,
        dpi=int(settings["dpi"]),
        bbox_inches="tight"
    )
    plt.close(fig)

    logger.info("Plot saved: %s", output_path)
