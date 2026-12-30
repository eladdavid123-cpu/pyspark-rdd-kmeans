# PySpark RDD K-Means Clustering

A distributed K-means clustering implementation in Python and **PySpark** built on Resilient Distributed Datasets (`RDD`) and `combineByKey` MapReduce-style aggregation. It drops the leading `id` column without collecting the full dataset to driver memory, supports custom initial centroids or `takeSample` initialization, checks convergence via a threshold (`ct`) and iteration cap (`num_iterations`), and rounds centroid coordinates to 5 decimal places.

## How It Works

```mermaid
flowchart LR
    A[DataFrame] --> B[Drop id column]
    B --> C[map: assign each point<br/>to the nearest centroid]
    C --> D[combineByKey: sum and<br/>count per cluster]
    D --> E[map: new centroid = mean]
    E --> F{Moved less than ct, or<br/>iteration limit reached?}
    F -->|no| C
    F -->|yes| G[Final centroids]
```

Only the centroids are collected to the driver. The points stay distributed.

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
- Java 17+ (required by Apache Spark / PySpark)

### Installation

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Example

`df` is a DataFrame with an id column followed by numeric features. Here it holds the Iris dataset, scaled to 0-1, and the first flower of each species is a starting centroid.

```python
from src.rdd_kmeans import get_spark_session, kmeans

spark = get_spark_session()
df = spark.read.csv("Iris.csv", header=True, inferSchema=True)

rows = df.collect()    # small dataset, used only to choose the starting points
start = [tuple(rows[i][1:]) for i in (0, 50, 100)]
centroids = kmeans(df, k=3, initial_centroids=start)
```

| Cluster | Sepal length | Sepal width | Petal length | Petal width | Setosa | Versicolor | Virginica |
|---|---|---|---|---|---|---|---|
| 1 | 0.196 | 0.591 | 0.079 | 0.060 | **50** | 0 | 0 |
| 2 | 0.441 | 0.307 | 0.576 | 0.549 | 0 | **47** | 14 |
| 3 | 0.707 | 0.451 | 0.797 | 0.825 | 0 | 3 | **36** |

Without seeing the species, the clusters match them for 133 of 150 flowers (89%).

If Python workers crash on Windows, run Spark with one worker: `spark-submit --master local[1] your_script.py`.
