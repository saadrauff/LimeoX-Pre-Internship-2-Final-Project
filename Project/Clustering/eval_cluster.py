
import numpy as np

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)


def cluster_statistics(labels):
    labels = np.asarray(labels)
    total = len(labels)

    noise_mask = labels == -1
    valid_labels = labels[~noise_mask]

    unique, counts = np.unique(
        valid_labels,
        return_counts=True
    )

    clusters = [
        {
            "cluster_id": int(cluster_id),
            "article_count": int(count),
            "percentage": round(
                float(count / total * 100), 4
            ) if total else 0.0
        }
        for cluster_id, count in zip(unique, counts)
    ]

    return {
        "total_articles": int(total),
        "total_clusters": int(len(unique)),
        "noise_count": int(noise_mask.sum()),
        "assigned_count": int((~noise_mask).sum()),
        "noise_percentage": round(
            float(noise_mask.sum() / total * 100), 4
        ) if total else 0.0,
        "cluster_size_min": int(counts.min()) if len(counts) else 0,
        "cluster_size_max": int(counts.max()) if len(counts) else 0,
        "cluster_size_mean": float(counts.mean()) if len(counts) else 0.0,
        "cluster_size_median": float(np.median(counts)) if len(counts) else 0.0,
        "clusters": clusters
    }


def evaluate_clustering(
    X,
    labels,
    sample_size=2000,
    seed=42,
    exclude_noise=True
):
    labels = np.asarray(labels)

    result = {
        "silhouette_score": None,
        "davies_bouldin_score": None,
        "calinski_harabasz_score": None,
        "evaluation_sample_size": 0,
        "metric_status": "completed",
        "metric_errors": {}
    }

    valid_mask = np.ones(len(labels), dtype=bool)

    if exclude_noise:
        valid_mask &= labels != -1

    indices = np.flatnonzero(valid_mask)

    if len(indices) < 3:
        result["metric_status"] = "insufficient_data"
        return result

    rng = np.random.default_rng(seed)

    if len(indices) > sample_size:
        indices = rng.choice(
            indices,
            size=sample_size,
            replace=False
        )

    sample_labels = labels[indices]
    unique = np.unique(sample_labels)

    result["evaluation_sample_size"] = int(len(indices))

    if len(unique) < 2:
        result["metric_status"] = "insufficient_clusters"
        return result

    if len(unique) >= len(indices):
        result["metric_status"] = "insufficient_samples_per_cluster"
        return result

    sample_X = np.asarray(
        X[indices],
        dtype=np.float32
    )

    metrics = {
        "silhouette_score": silhouette_score,
        "davies_bouldin_score": davies_bouldin_score,
        "calinski_harabasz_score": calinski_harabasz_score
    }

    for name, function in metrics.items():
        try:
            result[name] = float(
                function(sample_X, sample_labels)
            )
        except Exception as exc:
            result["metric_errors"][name] = str(exc)

    if result["metric_errors"]:
        result["metric_status"] = "partially_completed"

    return result


def separation_statistics(X, labels, seed=42, sample_per_cluster=500):
    """
    Calculates:
    - Mean intra-cluster distance from centroid.
    - Minimum inter-cluster centroid distance.
    - Mean inter-cluster centroid distance.

    Sampling keeps calculations practical for large datasets.
    """
    X = np.asarray(X, dtype=np.float32)
    labels = np.asarray(labels)

    rng = np.random.default_rng(seed)

    cluster_ids = [
        int(value)
        for value in np.unique(labels)
        if value != -1
    ]

    centroids = []
    intra_distances = []

    for cluster_id in cluster_ids:
        indices = np.flatnonzero(labels == cluster_id)

        if len(indices) == 0:
            continue

        selected = rng.choice(
            indices,
            size=min(sample_per_cluster, len(indices)),
            replace=False
        )

        points = X[selected]
        centroid = points.mean(axis=0)

        distances = np.linalg.norm(
            points - centroid,
            axis=1
        )

        centroids.append(centroid)

        intra_distances.append({
            "cluster_id": cluster_id,
            "cluster_size": int(len(indices)),
            "sample_size": int(len(selected)),
            "mean_intra_cluster_distance": float(distances.mean()),
            "max_intra_cluster_distance": float(distances.max())
        })

    if len(centroids) < 2:
        return {
            "intra_cluster": intra_distances,
            "mean_inter_cluster_centroid_distance": None,
            "minimum_inter_cluster_centroid_distance": None,
            "separation_status": "insufficient_clusters"
        }

    centroids = np.asarray(centroids, dtype=np.float32)

    differences = (
        centroids[:, None, :] - centroids[None, :, :]
    )

    distances = np.linalg.norm(
        differences,
        axis=2
    )

    upper = distances[np.triu_indices(len(centroids), k=1)]

    return {
        "intra_cluster": intra_distances,
        "mean_inter_cluster_centroid_distance": float(upper.mean()),
        "minimum_inter_cluster_centroid_distance": float(upper.min()),
        "separation_status": "completed"
    }
