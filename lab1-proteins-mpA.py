import multiprocessing as mp
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


proteins = "proteins.csv"
k_values = range(1, 11)
max_iterations = 100
tolerance = 0.0001
seed = 42
plot_sample_size = 50_000
workers = 4


def assign_chunk(task):
    """
    Assign one chunk of proteins to their nearest centroids.

    This function runs in a worker process.
    """
    data_chunk, centroids = task

    proteins = data_chunk[:, np.newaxis, :]
    cluster_centres = centroids[np.newaxis, :, :]

    squared_distances = np.sum(
        (proteins - cluster_centres) ** 2,
        axis=2,
    )

    return np.argmin(squared_distances, axis=1)



def assign_clusters_parallel(data, centroids, pool, number_of_workers):
    """
    Split the proteins, send chunks to workers, and join their labels.

    The data chunks are sent again on every K-means iteration.
    """
    chunks = np.array_split(data, number_of_workers)

    tasks = [
        (chunk, centroids)
        for chunk in chunks
    ]

    # pool.map preserves the order of tasks.
    label_chunks = pool.map(assign_chunk, tasks)

    return np.concatenate(label_chunks)


def update_centroids(data, labels, old_centroids, k):
    """Calculate a new mean centroid for each cluster."""
    centroids = old_centroids.copy()

    for cluster_id in range(k):
        cluster_points = data[labels == cluster_id]

        # Retain the previous centroid if the cluster is empty.
        if len(cluster_points) > 0:
            centroids[cluster_id] = np.mean(
                cluster_points,
                axis=0,
            )

    return centroids


def kmeans(
    data,
    k,
    pool,
    number_of_workers,
    max_iter=max_iterations,
    tolerance=tolerance,
    random_seed=seed,
):
    """Run K-means using worker processes for cluster assignment."""
    rng = np.random.default_rng(random_seed)

    initial_indices = rng.choice(
        len(data),
        size=k,
        replace=False,
    )

    centroids = data[initial_indices].copy()

    for iteration in range(max_iter):
        # The workers assign different chunks of proteins.
        labels = assign_clusters_parallel(
            data,
            centroids,
            pool,
            number_of_workers,
        )

        # The main process recalculates centroids from all proteins.
        new_centroids = update_centroids(
            data,
            labels,
            centroids,
            k,
        )

        centroid_movement = np.linalg.norm(
            new_centroids - centroids
        )

        centroids = new_centroids

        if centroid_movement < tolerance:
            break

    # Assign proteins once more using the final centroids.
    labels = assign_clusters_parallel(
        data,
        centroids,
        pool,
        number_of_workers,
    )

    inertia = float(
        np.sum((data - centroids[labels]) ** 2)
    )

    return labels, centroids, inertia, iteration + 1


def calculate_elbow(data, k_values, pool, number_of_workers):
    """Calculate the inertia for each candidate number of clusters."""
    inertias = []

    for k in k_values:
        _, _, inertia, iterations = kmeans(
            data,
            k,
            pool,
            number_of_workers,
            random_seed=seed + k,
        )

        inertias.append(inertia)

        print(
            f"k = {k}: "
            f"inertia = {inertia:.2f}, "
            f"iterations = {iterations}"
        )

    return np.array(inertias)


def choose_optimal_k(k_values, inertias):
    """
    Choose the elbow point farthest from the straight line
    joining the first and final points of the elbow curve.
    """
    values_of_k = np.asarray(
        list(k_values),
        dtype=float,
    )

    inertias = np.asarray(
        inertias,
        dtype=float,
    )

    x_range = values_of_k.max() - values_of_k.min()
    y_range = inertias.max() - inertias.min()

    if x_range == 0 or y_range == 0:
        return int(values_of_k[0])

    # Put both axes on a 0-to-1 scale before comparing distances.
    x = (values_of_k - values_of_k.min()) / x_range
    y = (inertias - inertias.min()) / y_range

    first_point = np.array([x[0], y[0]])
    last_point = np.array([x[-1], y[-1]])

    line = last_point - first_point
    line_length = np.linalg.norm(line)

    if line_length == 0:
        return int(values_of_k[0])

    distances = np.abs(
        line[0] * (first_point[1] - y)
        - (first_point[0] - x) * line[1]
    ) / line_length

    return int(values_of_k[np.argmax(distances)])


def find_longest_sequence_cluster(dataframe):
    """
    Find the cluster containing the greatest sequence length.

    If multiple clusters tie, choose the cluster with
    the highest hydrofob value.
    """
    statistics = dataframe.groupby("cluster").agg(
        max_sequence_length=("sequence_length", "max"),
        average_sequence_length=("sequence_length", "mean"),
        maximum_hydrofob=("hydrofob", "max"),
    )

    highest_length = statistics["max_sequence_length"].max()

    candidates = statistics[
        statistics["max_sequence_length"] == highest_length
    ]

    selected_cluster = candidates["maximum_hydrofob"].idxmax()

    return (
        int(selected_cluster),
        int(
            statistics.loc[
                selected_cluster,
                "max_sequence_length",
            ]
        ),
        float(
            statistics.loc[
                selected_cluster,
                "average_sequence_length",
            ]
        ),
    )


def create_plots(
    k_values,
    inertias,
    optimal_k,
    dataframe,
    labels,
    centroids,
):
    """Create all three figures after the execution timer stops."""
    figures = []

    # Plot 1: Elbow graph.
    elbow_figure, elbow_axis = plt.subplots(figsize=(8, 5))

    elbow_axis.plot(
        list(k_values),
        inertias,
        marker="o",
        label="Inertia",
    )

    # The straight line used to find the elbow.
    elbow_axis.plot(
        [min(k_values), max(k_values)],
        [inertias[0], inertias[-1]],
        color="gray",
        linestyle=":",
        label="Reference line",
    )

    elbow_axis.axvline(
        optimal_k,
        color="red",
        linestyle="--",
        label=f"Chosen k = {optimal_k}",
    )

    elbow_axis.set_title("Elbow graph")
    elbow_axis.set_xlabel("Number of clusters (k)")
    elbow_axis.set_ylabel("Inertia")
    elbow_axis.legend()
    elbow_axis.grid(alpha=0.3)

    figures.append(elbow_figure)

    # Plot 2: Cluster scatter plot.
    number_points_to_plot = min(
        plot_sample_size,
        len(dataframe),
    )

    rng = np.random.default_rng(seed)

    sample_indices = rng.choice(
        len(dataframe),
        size=number_points_to_plot,
        replace=False,
    )

    clusters_figure, clusters_axis = plt.subplots(
        figsize=(9, 6)
    )

    clusters_axis.scatter(
        dataframe["enzyme"].to_numpy()[sample_indices],
        dataframe["hydrofob"].to_numpy()[sample_indices],
        c=labels[sample_indices],
        cmap="tab10",
        s=5,
        alpha=0.5,
    )

    clusters_axis.scatter(
        centroids[:, 0],
        centroids[:, 1],
        c="black",
        marker="X",
        s=180,
        label="Centroids",
    )

    clusters_axis.set_title(
        f"K-means clusters (k = {optimal_k})"
    )
    clusters_axis.set_xlabel("Enzyme")
    clusters_axis.set_ylabel("Hydrofob")
    clusters_axis.legend()

    figures.append(clusters_figure)

    # Plot 3: Heatmap of centroid values.
    heatmap_figure, heatmap_axis = plt.subplots(
        figsize=(7, 5)
    )

    image = heatmap_axis.imshow(
        centroids,
        cmap="viridis",
        aspect="auto",
    )

    heatmap_axis.set_title("Heat map of cluster centroids")
    heatmap_axis.set_xlabel("Attribute")
    heatmap_axis.set_ylabel("Cluster")

    heatmap_axis.set_xticks(
        [0, 1],
        labels=["enzyme", "hydrofob"],
    )

    heatmap_axis.set_yticks(
        range(len(centroids)),
        labels=[
            f"Cluster {cluster_id}"
            for cluster_id in range(len(centroids))
        ],
    )

    heatmap_figure.colorbar(
        image,
        ax=heatmap_axis,
        label="Centroid value",
    )

    figures.append(heatmap_figure)

    return figures


def main():
    # Include loading and all computations in the measured time.
    start_time = time.perf_counter()

    dataframe = pd.read_csv(proteins)

    # This column is created in memory; proteins.csv is unchanged.
    dataframe["sequence_length"] = dataframe["sequence"].str.len()

    data = dataframe[
        ["enzyme", "hydrofob"]
    ].to_numpy(dtype=np.float64)

    number_of_workers = min(workers, len(data))

    print(f"Rows read: {len(dataframe):,}")
    print(f"Worker processes: {number_of_workers}")

    # Reuse the same worker pool for every k and the final run.
    context = mp.get_context("spawn")

    with context.Pool(processes=number_of_workers) as pool:
        print("Calculating elbow values...")

        inertias = calculate_elbow(
            data,
            k_values,
            pool,
            number_of_workers,
        )

        optimal_k = choose_optimal_k(
            k_values,
            inertias,
        )

        print(f"Chosen optimal k: {optimal_k}")
        print("Running final K-means clustering...")

        labels, centroids, final_inertia, final_iterations = (
            kmeans(
                data,
                optimal_k,
                pool,
                number_of_workers,
            )
        )

    dataframe["cluster"] = labels

    cluster_id, maximum_length, average_length = (
        find_longest_sequence_cluster(dataframe)
    )

    # End timing before producing or displaying figures.
    execution_time = time.perf_counter() - start_time

    print()
    print(f"Final inertia: {final_inertia:.2f}")
    print(f"Final K-means iterations: {final_iterations}")

    print(
        "Cluster with highest sequence length -> "
        f"id: {cluster_id}, "
        f"highest value: {maximum_length}, "
        f"average sequence length: {average_length:.2f}"
    )

    print(
        f"Execution time (multiprocessing basic): "
        f"{execution_time:.4f} seconds"
    )

    figures = create_plots(
        k_values,
        inertias,
        optimal_k,
        dataframe,
        labels,
        centroids,
    )

    for figure in figures:
        figure.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
