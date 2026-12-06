
import sys
import time
import gc
import traceback

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from utils import (
    load_config,
    setup_logging,
    set_seed,
    ensure_dir,
    save_json,
    load_features,
    build_representation,
    reduce_dimensions
)

from cluster import (
    run_kmeans,
    run_dbscan_experiments,
    run_hierarchical,
    save_cluster_plot
)

from eval_cluster import (
    evaluate_clustering,
    cluster_statistics,
    separation_statistics
)


BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_DIR / "Clustering" / "config.json"


def representative_articles(data, labels, max_articles=5, seed=42):
    results = []
    labels = np.asarray(labels)

    rng = np.random.default_rng(seed)

    for cluster_id in np.unique(labels):
        if cluster_id == -1:
            continue

        indices = np.flatnonzero(labels == cluster_id)

        if len(indices) == 0:
            continue

        selected = rng.choice(
            indices,
            size=min(max_articles, len(indices)),
            replace=False
        )

        articles = []

        for idx in selected:
            row = data.iloc[int(idx)]

            article = {
                "article_id": str(row.get("article_id", idx)),
                "title": str(row.get("title", "") or ""),
                "summary": str(row.get("summary", "") or "")
            }

            articles.append(article)

        results.append({
            "cluster_id": int(cluster_id),
            "representative_articles": articles
        })

    return results


def main():
    start_time = time.time()

    config = load_config(CONFIG_PATH)
    seed = int(config["project"]["random_seed"])

    set_seed(seed)

    output_dir = BASE_DIR / config["paths"]["output_directory"]

    ensure_dir(output_dir)
    ensure_dir(output_dir / "logs")

    logger = setup_logging(BASE_DIR, config)

    logger.info("=" * 75)
    logger.info("NEWS ARTICLE MULTI-REPRESENTATION CLUSTERING")
    logger.info("=" * 75)

    data, feature_index, tfidf, semantic = load_features(
        config,
        BASE_DIR,
        logger
    )

    total_rows = len(data)
    cluster_data = data.copy()

    comparison_rows = []
    all_cluster_statistics = []
    all_similarity_statistics = []

    summary = {
        "project": "News Article Multi-Representation Clustering",
        "dataset_rows": total_rows,
        "random_seed": seed,
        "representations": {},
        "completed_experiments": 0,
        "failed_experiments": 0,
        "degenerate_experiments": 0,
        "overall_status": "running"
    }

    def save_progress():
        temp_csv = output_dir / "cluster_data.tmp.csv"

        cluster_data.to_csv(
            temp_csv,
            index=False,
            encoding="utf-8-sig"
        )

        temp_csv.replace(output_dir / "cluster_data.csv")

        comparison = pd.DataFrame(comparison_rows)

        comparison.to_csv(
            output_dir / "algorithm_comparison.csv",
            index=False
        )

        comparison.to_csv(
            output_dir / "all_representations_comparison.csv",
            index=False
        )

        save_json(
            all_cluster_statistics,
            output_dir / "cluster_statistics.json"
        )

        save_json(
            all_similarity_statistics,
            output_dir / "similarity_statistics.json"
        )

        save_json(
            summary,
            output_dir / "summary.json"
        )

    def record_failure(representation, algorithm, error, parameters=None):
        row = {
            "representation": representation,
            "algorithm": algorithm,
            "status": "failed",
            "fit_rows": 0,
            "error": str(error)
        }

        if parameters:
            row.update(parameters)

        comparison_rows.append(row)

        summary["failed_experiments"] += 1

        representation_summary = summary["representations"].get(
            representation,
            {"status": "running", "algorithms": {}}
        )

        representation_summary.setdefault("algorithms", {})[
            algorithm
        ] = row

        summary["representations"][representation] = representation_summary

        logger.exception(
            "EXPERIMENT FAILED | representation=%s | algorithm=%s | error=%s",
            representation,
            algorithm,
            error
        )

        save_progress()

    def process_result(
        representation,
        representation_summary,
        X,
        algorithm,
        labels,
        model_path=None,
        parameters=None
    ):
        labels = np.asarray(labels, dtype=np.int32)

        if len(labels) != total_rows:
            raise ValueError(
                f"Label count mismatch: {len(labels)} != {total_rows}"
            )

        safe_name = (
            algorithm.lower()
            .replace(" ", "_")
            .replace(".", "_")
        )

        labels_dir = output_dir / representation / "labels"
        ensure_dir(labels_dir)

        labels_path = labels_dir / f"{safe_name}_labels.npy"

        np.save(labels_path, labels)

        evaluation = evaluate_clustering(
            X=X,
            labels=labels,
            sample_size=int(config["evaluation"]["sample_size"]),
            seed=int(config["evaluation"]["random_seed"]),
            exclude_noise=bool(
                config["evaluation"]["exclude_noise_from_density_metrics"]
            )
        )

        statistics = cluster_statistics(labels)

        separation = separation_statistics(
            X=X,
            labels=labels,
            seed=seed
        )

        quality_status = "valid_clusters"

        if statistics["total_clusters"] < 2:
            quality_status = "degenerate_fewer_than_two_clusters"

        if (
            algorithm.startswith("DBSCAN")
            and statistics["noise_percentage"] >= 99.0
        ):
            quality_status = "excessive_noise"

        row = {
            "representation": representation,
            "algorithm": algorithm,
            "status": "completed",
            "quality_status": quality_status,
            "fit_rows": total_rows,
            "model_path": str(model_path) if model_path else None,
            "labels_path": str(labels_path),
            "error": None,
            **evaluation,
            "total_clusters": statistics["total_clusters"],
            "noise_count": statistics["noise_count"],
            "assigned_count": statistics["assigned_count"],
            "noise_percentage": statistics["noise_percentage"],
            "cluster_size_min": statistics["cluster_size_min"],
            "cluster_size_max": statistics["cluster_size_max"],
            "cluster_size_mean": statistics["cluster_size_mean"],
            "cluster_size_median": statistics["cluster_size_median"],
            "mean_inter_cluster_centroid_distance": (
                separation["mean_inter_cluster_centroid_distance"]
            ),
            "minimum_inter_cluster_centroid_distance": (
                separation["minimum_inter_cluster_centroid_distance"]
            )
        }

        if parameters:
            row.update(parameters)

        comparison_rows.append(row)

        column_name = f"{representation}_{safe_name}_cluster_id"
        cluster_data[column_name] = labels

        cluster_detail = {
            "representation": representation,
            "algorithm": algorithm,
            **statistics,
            "representatives": representative_articles(
                data,
                labels,
                max_articles=5,
                seed=seed
            )
        }

        all_cluster_statistics.append(cluster_detail)

        all_similarity_statistics.append({
            "representation": representation,
            "algorithm": algorithm,
            "intra_cluster": separation["intra_cluster"],
            "mean_inter_cluster_centroid_distance": (
                separation["mean_inter_cluster_centroid_distance"]
            ),
            "minimum_inter_cluster_centroid_distance": (
                separation["minimum_inter_cluster_centroid_distance"]
            ),
            "separation_status": separation["separation_status"]
        })

        if config["visualization"]["enabled"]:
            try:
                plot_path = (
                    output_dir
                    / representation
                    / "plots"
                    / f"{safe_name}.png"
                )

                save_cluster_plot(
                    X=X,
                    labels=labels,
                    title=f"{representation} | {algorithm}",
                    output_path=plot_path,
                    config=config,
                    logger=logger
                )

                row["plot_path"] = str(plot_path)

            except Exception as exc:
                logger.exception(
                    "Plot failed for %s: %s",
                    algorithm,
                    exc
                )
                row["visualization_error"] = str(exc)

        representation_summary["algorithms"][algorithm] = row

        summary["completed_experiments"] += 1

        if quality_status != "valid_clusters":
            summary["degenerate_experiments"] += 1

        logger.info(
            "RESULT | representation=%s | algorithm=%s | "
            "status=%s | quality=%s | clusters=%s | noise=%s | "
            "silhouette=%s",
            representation,
            algorithm,
            row["status"],
            quality_status,
            statistics["total_clusters"],
            statistics["noise_count"],
            evaluation["silhouette_score"]
        )

        # Save labels and all reports after every algorithm.
        save_progress()

        del labels
        gc.collect()

    # --------------------------------------------------------
    # REPRESENTATIONS
    # --------------------------------------------------------

    for representation in config["project"]["representations"]:
        logger.info("=" * 75)
        logger.info("STARTING REPRESENTATION: %s", representation)

        representation_start = time.time()

        representation_dir = output_dir / representation

        ensure_dir(representation_dir / "models")
        ensure_dir(representation_dir / "plots")
        ensure_dir(representation_dir / "labels")

        representation_summary = {
            "status": "running",
            "rows": total_rows,
            "algorithms": {}
        }

        summary["representations"][representation] = (
            representation_summary
        )

        X = None
        pca_model = None

        try:
            raw_matrix = build_representation(
                representation,
                tfidf,
                semantic,
                config
            )

            logger.info(
                "Representation built | name=%s | shape=%s",
                representation,
                raw_matrix.shape
            )

            X, pca_model = reduce_dimensions(
                matrix=raw_matrix,
                components=config["features"]["pca_components"],
                batch_size=config["features"]["pca_batch_size"],
                seed=seed,
                logger=logger
            )

            del raw_matrix
            gc.collect()

            pca_path = (
                representation_dir / "models" / "pca.joblib"
            )

            joblib.dump(
                pca_model,
                pca_path,
                compress=1
            )

            representation_summary["features"] = int(X.shape[1])
            representation_summary["pca_model"] = str(pca_path)

            del pca_model
            pca_model = None
            gc.collect()

            # MiniBatchKMeans
            if config["minibatch_kmeans"]["enabled"]:
                try:
                    model_path = (
                        representation_dir
                        / "models"
                        / "minibatch_kmeans.joblib"
                    )

                    labels = run_kmeans(
                        X,
                        config,
                        model_path,
                        logger
                    )

                    process_result(
                        representation,
                        representation_summary,
                        X,
                        "MiniBatchKMeans",
                        labels,
                        model_path
                    )

                    del labels
                    gc.collect()

                except Exception as exc:
                    record_failure(
                        representation,
                        "MiniBatchKMeans",
                        exc
                    )

            # DBSCAN
            if config["dbscan"]["enabled"]:
                try:
                    results = run_dbscan_experiments(
                        X,
                        config,
                        representation_dir,
                        logger
                    )

                    for result in results:
                        if result["status"] == "completed":
                            process_result(
                                representation,
                                representation_summary,
                                X,
                                result["name"],
                                result["labels"],
                                result["model_path"],
                                {
                                    "eps": result["eps"],
                                    "min_samples": result["min_samples"],
                                    "quality_status": result["quality_status"]
                                }
                            )
                        else:
                            record_failure(
                                representation,
                                result["name"],
                                result["error"],
                                {
                                    "eps": result["eps"],
                                    "min_samples": result["min_samples"]
                                }
                            )

                        del result
                        gc.collect()

                    del results

                except Exception as exc:
                    record_failure(
                        representation,
                        "DBSCAN_STAGE",
                        exc
                    )

            # Hierarchical
            if config["hierarchical"]["enabled"]:
                try:
                    model_path = (
                        representation_dir
                        / "models"
                        / "hierarchical_model.joblib"
                    )

                    labels = run_hierarchical(
                        X,
                        config,
                        model_path,
                        logger
                    )

                    process_result(
                        representation,
                        representation_summary,
                        X,
                        "Hierarchical",
                        labels,
                        model_path
                    )

                    del labels
                    gc.collect()

                except Exception as exc:
                    record_failure(
                        representation,
                        "Hierarchical",
                        exc
                    )

            representation_summary["status"] = "completed"

        except Exception as exc:
            representation_summary["status"] = "failed"
            representation_summary["error"] = str(exc)

            summary["failed_experiments"] += 1

            logger.exception(
                "Representation failed: %s",
                representation
            )

        finally:
            representation_summary["duration_seconds"] = round(
                time.time() - representation_start,
                2
            )

            save_progress()

            del X
            del pca_model

            gc.collect()

    # --------------------------------------------------------
    # FINAL STATUS
    # --------------------------------------------------------

    summary["total_duration_seconds"] = round(
        time.time() - start_time,
        2
    )

    summary["overall_status"] = (
        "completed"
        if summary["failed_experiments"] == 0
        else "completed_with_errors"
    )

    save_progress()

    logger.info("=" * 75)
    logger.info("CLUSTERING PIPELINE FINISHED")
    logger.info("Rows: %s", total_rows)
    logger.info("Completed experiments: %s", summary["completed_experiments"])
    logger.info("Failed experiments: %s", summary["failed_experiments"])
    logger.info("Degenerate experiments: %s", summary["degenerate_experiments"])
    logger.info("Duration: %.2f seconds", summary["total_duration_seconds"])
    logger.info("Status: %s", summary["overall_status"])
    logger.info("=" * 75)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nClustering interrupted by user.")
        sys.exit(1)
    except Exception:
        traceback.print_exc()
        sys.exit(1)
