import math
from typing import Optional, Sequence

import numpy as np
from pyspark.sql import DataFrame, SparkSession


def get_spark_session(app_name: str = "SparkRDDKMeans") -> SparkSession:
    """Return an active SparkSession or create one with the given application name."""
    return SparkSession.builder.appName(app_name).getOrCreate()


def _euclidean_distance(point_a: Sequence[float], point_b: Sequence[float]) -> float:
    """Compute Euclidean distance between two equal-length numeric vectors."""
    arr_a = np.asarray(point_a, dtype=float)
    arr_b = np.asarray(point_b, dtype=float)
    return float(np.linalg.norm(arr_a - arr_b))


def kmeans(
    data: DataFrame,
    k: int,
    ct: float = 0.0001,
    num_iterations: int = 30,
    initial_centroids: Optional[list[tuple[float, ...]]] = None,
) -> list[tuple[float, ...]]:
    """Run K-means clustering on a PySpark DataFrame using RDD MapReduce combiners."""
    # Exclude the leading `id` column without collecting the full dataset to driver memory.
    points_rdd = data.rdd.map(lambda row: tuple(float(x) for x in row[1:]))

    if initial_centroids is None:
        centroids: list[tuple[float, ...]] = [
            tuple(float(x) for x in pt) for pt in points_rdd.takeSample(False, k)
        ]
    else:
        centroids = [tuple(float(x) for x in c) for c in initial_centroids]

    def mapper(sample: tuple[float, ...]) -> tuple[int, tuple[float, ...]]:
        """Assign a single data point to the index of its nearest centroid."""
        nearest_idx = 0
        min_dist = math.inf
        for idx, centroid in enumerate(centroids):
            dist = _euclidean_distance(sample, centroid)
            if dist < min_dist:
                min_dist = dist
                nearest_idx = idx
        return (nearest_idx, sample)

    def create_combiner(point: tuple[float, ...]) -> tuple[list[float], int]:
        """Initialize a partition combiner accumulator with a point and count of 1."""
        return ([float(x) for x in point], 1)

    def merge_value(
        acc: tuple[list[float], int], point: tuple[float, ...]
    ) -> tuple[list[float], int]:
        """Add a point into a local partition accumulator."""
        running_sum, count = acc
        updated_sum = [
            running_sum[i] + float(point[i]) for i in range(len(running_sum))
        ]
        return (updated_sum, count + 1)

    def merge_combiners(
        acc1: tuple[list[float], int], acc2: tuple[list[float], int]
    ) -> tuple[list[float], int]:
        """Merge two partial accumulators across partitions."""
        sum1, count1 = acc1
        sum2, count2 = acc2
        merged_sum = [sum1[i] + sum2[i] for i in range(len(sum1))]
        return (merged_sum, count1 + count2)

    def reducer(
        cluster_item: tuple[int, tuple[list[float], int]],
    ) -> tuple[int, tuple[float, ...]]:
        """Compute the mean centroid vector for a cluster accumulator."""
        cluster_id, (total_vec, total_count) = cluster_item
        mean_vec = tuple(val / total_count for val in total_vec)
        return (cluster_id, mean_vec)

    for _ in range(num_iterations):
        new_centroid_pairs = dict(
            points_rdd.map(mapper)
            .combineByKey(create_combiner, merge_value, merge_combiners)
            .map(reducer)
            .collect()
        )

        updated_centroids: list[tuple[float, ...]] = [
            new_centroid_pairs.get(idx, centroids[idx])
            for idx in range(len(centroids))
        ]

        max_shift = max(
            _euclidean_distance(prev_c, curr_c)
            for prev_c, curr_c in zip(centroids, updated_centroids)
        )
        centroids = updated_centroids

        if max_shift < ct:
            break

    return [tuple(round(coord, 5) for coord in centroid) for centroid in centroids]
```[cite: 40, 41, 42, 43, 44]

Would you like `README.md`, `requirements.txt`, and `.gitignore` for `pyspark-rdd-kmeans` next?
