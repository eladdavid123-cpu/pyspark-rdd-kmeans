# PySpark RDD K-Means Clustering

A distributed K-means clustering implementation in Python and **PySpark** built on Resilient Distributed Datasets (`RDD`) and `combineByKey` MapReduce-style aggregation. It drops the leading `id` column without collecting the full dataset to driver memory, supports custom initial centroids or `takeSample` initialization, checks convergence via a threshold (`ct`) and iteration cap (`num_iterations`), and rounds centroid coordinates to 5 decimal places.

## Architecture & Implementation Details

- **Leading ID Exclusion & Initialization (`kmeans`)**
  - Reads feature vectors from a PySpark `DataFrame` by mapping rows via `row[1:]` into numeric tuples without calling `.collect()` on the raw dataset.
  - Initializes centroids from `initial_centroids` when provided, or samples `k` points with `takeSample(False, k)`.
- **MapReduce & Combiner Pipeline**
  - `mapper(sample)` assigns each data point to its nearest centroid by Euclidean distance and emits `(cluster_index, sample)`.
  - `create_combiner`, `merge_value`, and `merge_combiners` accumulate `(sum_vector, count)` per cluster across partitions via `combineByKey`, changing the value type from a point to a partial accumulator before reduction.
  - `reducer(cluster_item)` computes the mean vector for each cluster before collecting small centroid results to the driver.
- **Stopping Criteria & Formatting**
  - Stops early when the maximum Euclidean shift across centroids is below `ct`, or after `num_iterations`, returning coordinate tuples rounded to 5 decimal places.

## Setup & Usage

### Prerequisites
- Python 3.10+
- Java (required by Apache Spark / PySpark)

### Installation

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
