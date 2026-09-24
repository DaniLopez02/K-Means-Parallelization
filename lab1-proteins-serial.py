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


def assign_clusters(data, centroids):
    """
    Assign every protein to the closest centroid.

    data contains [enzyme, hydrofob] for every protein.
    centroids contains the current centre of every cluster.
    """
    # Calculate squared Euclidean distance from each protein
    # to each centroid.
    squared_distances = np.sum(
        (data[:, np.newaxis, :] - centroids[np.newaxis, :, :]) ** 2,
        axis=2,
    )

    # For each protein, return the index of the closest centroid.
    return np.argmin(squared_distances, axis=1)


def update_centroids(data, labels, old_centroids, k):
    """
    Calculate a new centroid for every cluster.

    A centroid is the average enzyme and hydrofob value
    of all proteins assigned to that cluster.
    """
    centroids = old_centroids.copy()

    for cluster_id in range(k):
        # Keep only proteins assigned to the current cluster.
        cluster_points = data[labels == cluster_id]

        # Avoid an error if a cluster has no proteins.
        # In that case, keep its previous centroid.
        if len(cluster_points) > 0:
            centroids[cluster_id] = np.mean(cluster_points, axis=0)

    return centroids


def kmeans(
    data,
    k,
    max_iter=max_iterations,
    tolerance=tolerance,
    seed=seed,
):
    """
    Run the K-means algorithm.

    Returns:
        labels: Cluster ID assigned to each protein.
        centroids: Final coordinates of all centroids.
        inertia: Total squared distance to assigned centroids.
        iterations: Number of iterations performed.
    """

    rng = np.random.default_rng(seed)

    # Select k different proteins randomly as initial centroids.
    initial_indices = rng.choice(
        len(data),
        size=k,
        replace=False,
    )

    centroids = data[initial_indices].copy()

    for iteration in range(max_iter):
        # Step 1: Assign each protein to its nearest centroid.
        labels = assign_clusters(data, centroids)

        # Step 2: Recalculate centroid positions.
        new_centroids = update_centroids(
            data,
            labels,
            centroids,
            k,
        )

        # Measure how much the centroids moved.
        centroid_movement = np.linalg.norm(
            new_centroids - centroids
        )

        centroids = new_centroids

        # Stop if centroid positions barely change.
        if centroid_movement < tolerance:
            break

    # One final assignment using the final centroids.
    labels = assign_clusters(data, centroids)

    # Inertia is the total squared distance between every protein
    # and the centroid of its assigned cluster.
    inertia = float(
        np.sum((data - centroids[labels]) ** 2)
    )

    return labels, centroids, inertia, iteration + 1


def calculate_elbow(data, k_values):
    """
    Run K-means with different values of k.

    The resulting inertia values are used to create the elbow graph.
    """
    inertias = []

    for k in k_values:
        _, _, inertia, iterations = kmeans(
            data,
            k,
            seed=seed + k,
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
    Choose the elbow point.

    The selected point has the greatest distance from the straight
    line joining the first and final points of the elbow curve.
    """

    k_values = np.asarray(list(k_values), dtype=float)
    inertias = np.asarray(inertias, dtype=float)

    # Normalize both axes from 0 to 1.
    # This prevents inertia values from dominating k values.
    x_range = k_values.max() - k_values.min()
    y_range = inertias.max() - inertias.min()

    if x_range == 0 or y_range == 0:
        return int(k_values[0])

    x = (k_values - k_values.min()) / x_range
    y = (inertias - inertias.min()) / y_range

    first_point = np.array([x[0], y[0]])
    last_point = np.array([x[-1], y[-1]])

    line = last_point - first_point
    line_length = np.linalg.norm(line)

    if line_length == 0:
        return int(k_values[0])

    # Perpendicular distance from every elbow point to the line.
    distances = np.abs(
        line[0] * (first_point[1] - y)
        - (first_point[0] - x) * line[1]
    ) / line_length

    return int(k_values[np.argmax(distances)])


def find_longest_sequence_cluster(dataframe):
    """
    Find the cluster with the highest sequence length.

    If more than one cluster has the same maximum sequence length,
    select the one with the greatest hydrofob value.

    Returns:
        cluster_id
        maximum_sequence_length
        average_sequence_length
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
    """
    Create all required plots after timing has finished.
    """
    figures = []

    # Plot 1: Elbow graph original
    elbow_figure, elbow_axis = plt.subplots(figsize=(8, 5))

    elbow_axis.plot(
        list(k_values),
        inertias,
        marker="o",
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

    # Plot 2: Elbow graph with the perpendicular distance
    proj_figure, proj_axis = plt.subplots(figsize=(8, 5))

    proj_axis.plot(
        list(k_values),
        inertias,
        color="black",
        linestyle="--",
        marker="o",
        markerfacecolor="white",
        markeredgecolor="black",
        label="Inertia (WCSS)",
    )

    # Perpendicular line with the highest distance from the elbow curve to the line connecting the first and last points.
    k_arr = np.asarray(list(k_values), dtype=float)
    x_range = k_arr.max() - k_arr.min()
    y_range = inertias.max() - inertias.min()

    x_norm = (k_arr - k_arr.min()) / x_range
    y_norm = (inertias - inertias.min()) / y_range

    p1_norm = np.array([x_norm[0], y_norm[0]])
    p2_norm = np.array([x_norm[-1], y_norm[-1]])

    opt_idx = list(k_values).index(optimal_k)
    p0_norm = np.array([x_norm[opt_idx], y_norm[opt_idx]])

    line_vec = p2_norm - p1_norm
    t = np.dot(p0_norm - p1_norm, line_vec) / np.dot(line_vec, line_vec)
    proj_norm = p1_norm + t * line_vec

    proj_x = proj_norm[0] * x_range + k_arr.min()
    proj_y = proj_norm[1] * y_range + inertias.min()

    # Base line from k1 to k10
    proj_axis.plot(
        [k_arr[0], k_arr[-1]],
        [inertias[0], inertias[-1]],
        color="#d95f02",
        linewidth=1.5,
        label="Baseline",
    )

    # Perpendicular distance 
    proj_axis.plot(
        [optimal_k, proj_x],
        [inertias[opt_idx], proj_y],
        color="#377eb8",
        linestyle="--",
        linewidth=1.5,
        label=f"Perpendicular distance (k={optimal_k})",
    )

    proj_axis.set_title("Elbow Method with Distance Projection")
    proj_axis.set_xlabel("Number of clusters (k)")
    proj_axis.set_ylabel("Inertia")
    proj_axis.legend()
    proj_axis.grid(alpha=0.3)
    proj_axis.set_xticks(list(k_values))

    figures.append(proj_figure)

    # Plot 3: Clusters and centroids
    sample_size = min(plot_sample_size, len(dataframe))

    rng = np.random.default_rng(seed)

    sample_indices = rng.choice(
        len(dataframe),
        size=sample_size,
        replace=False,
    )

    clusters_figure, clusters_axis = plt.subplots(figsize=(9, 6))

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

    # Plot 4: Heat map of centroid attributes
    heatmap_figure, heatmap_axis = plt.subplots(figsize=(7, 5))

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
    # Timing starts before the CSV is read.
    start_time = time.perf_counter()

    # Load the dataset.
    dataframe = pd.read_csv(proteins)

    # Calculate sequence length in memory only.
    # proteins.csv is not modified.
    dataframe["sequence_length"] = dataframe["sequence"].str.len()

    # K-means uses only the two required numerical attributes.
    data = dataframe[
        ["enzyme", "hydrofob"]
    ].to_numpy(dtype=np.float64)

    print(f"Rows read: {len(dataframe):,}")
    print("Calculating elbow values...")

    # Test values of k from 1 to 10.
    inertias = calculate_elbow(data, k_values)

    # Select the optimum number of clusters.
    optimal_k = choose_optimal_k(k_values, inertias)

    print(f"Chosen optimal k: {optimal_k}")
    print("Running final K-means clustering...")

    # Run final clustering with selected k.
    labels, centroids, final_inertia, final_iterations = kmeans(
        data,
        optimal_k,
    )

    # Add cluster labels only to the in-memory DataFrame.
    dataframe["cluster"] = labels

    # Find the required sequence-length result.
    cluster_id, maximum_length, average_length = (
        find_longest_sequence_cluster(dataframe)
    )

    # Timing stops before plots are created and displayed.
    end_time = time.perf_counter()
    execution_time = end_time - start_time

    print()
    print(f"Final inertia: {final_inertia:.2f}")
    print(f"Final K-means iterations: {final_iterations}")

    print(
        "Cluster with highest sequence length -> "
        f"id: {cluster_id}, "
        f"highest value: {maximum_length}, "
        f"average sequence length: {average_length:.2f}"
    )

    print(f"Execution time (serial): {execution_time:.4f} seconds")

    # Create and show figures after timing is complete.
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
