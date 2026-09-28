"""Threading across the independent K-means elbow tasks."""

from multiprocessing.dummy import Pool as ThreadPool
import os
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

proteins = "proteins2.csv"
k_values = range(1, 11)
max_iterations = 100
tolerance = 0.0001
seed = 42
plot_sample_size = 50_000

#SpeedUp Serial execution (2000000 dataset)
serial_execution_time = 70.3763  

threads = os.cpu_count()


def assign_clusters(data, centroids):
    squared_distances = np.sum(
        (data[:, np.newaxis, :] - centroids[np.newaxis, :, :]) ** 2,
        axis=2,
    )
    return np.argmin(squared_distances, axis=1)


def update_centroids(data, labels, old_centroids, k):
    centroids = old_centroids.copy()
    for cluster_id in range(k):
        cluster_points = data[labels == cluster_id]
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
    rng = np.random.default_rng(seed)

    initial_indices = rng.choice(
        len(data),
        size=k,
        replace=False,
    )

    centroids = data[initial_indices].copy()

    for iteration in range(max_iter):
        labels = assign_clusters(data, centroids)
        new_centroids = update_centroids(
            data,
            labels,
            centroids,
            k,
        )

        centroid_movement = np.linalg.norm(new_centroids - centroids)
        centroids = new_centroids

        if centroid_movement < tolerance:
            break

    labels = assign_clusters(data, centroids)
    inertia = float(np.sum((data - centroids[labels]) ** 2))

    return labels, centroids, inertia, iteration + 1


# --- WORKER TASK FOR THREADING ---
def _run_kmeans_task(data, k, base_seed):
    """Run one K-means instance inside a worker thread."""
    _, _, inertia, iterations = kmeans(
        data,
        k,
        seed=base_seed + k,
    )
    return k, inertia, iterations


def calculate_elbow_parallel(data, k_values):
    """Ejecuta K-means para todos los valores de k en paralelo sobre los núcleos de la CPU."""
    args = [(data, k, seed) for k in k_values]

    num_threads = threads

    with ThreadPool(processes=num_threads) as pool:
        results = pool.starmap(_run_kmeans_task, args, chunksize=1)

    # Reordenar por k para asegurar la consistencia de la salida
    results.sort(key=lambda item: item[0])

    inertias = []
    for k, inertia, iterations in results:
        inertias.append(inertia)
        print(
            f"k = {k}: "
            f"inertia = {inertia:.2f}, "
            f"iterations = {iterations}"
        )

    return np.array(inertias)


def choose_optimal_k(k_values, inertias):
    k_values = np.asarray(list(k_values), dtype=float)
    inertias = np.asarray(inertias, dtype=float)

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

    distances = np.abs(
        line[0] * (first_point[1] - y) - (first_point[0] - x) * line[1]
    ) / line_length

    return int(k_values[np.argmax(distances)])


def find_longest_sequence_cluster(dataframe):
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
    execution_time
):
    figures = []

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

    proj_axis.plot(
        [k_arr[0], k_arr[-1]],
        [inertias[0], inertias[-1]],
        color="#d95f02",
        linewidth=1.5,
        label="Baseline",
    )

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
    # Plot 5: Amdahl's Law vs Real Experimental Speedup
    amdahl_figure, amdahl_axis = plt.subplots(figsize=(9, 6))

    num_cores = threads or 16
    thread_range = np.arange(1, num_cores + 1)

    # Ley de Amdahl teórica: p=0.90 y p=0.95
    p_90, p_95 = 0.90, 0.95
    amdahl_90 = 1 / ((1 - p_90) + (p_90 / thread_range))
    amdahl_95 = 1 / ((1 - p_95) + (p_95 / thread_range))

    # Cálculo del Speedup Real alcanzado en la ejecución
    real_speedup = serial_execution_time / execution_time

    amdahl_axis.plot(
        thread_range,
        amdahl_95,
        "r--",
        linewidth=2,
        label="Amdahl Law (Theoretical p=95%)",
    )
    amdahl_axis.plot(
        thread_range,
        amdahl_90,
        color="orange",
        linestyle="--",
        linewidth=2,
        label="Amdahl Law (Theoretical p=90%)",
    )
    amdahl_axis.plot(
        thread_range,
        thread_range,
        "k:",
        alpha=0.4,
        label="Ideal Linear Speedup (S = N)",
    )

    amdahl_axis.scatter(
        [num_cores],
        [real_speedup],
        color="#2b5c8f",
        s=150,
        zorder=5,
        marker="o",
        label=f"Experimental Speedup ({real_speedup:.2f}x)",
    )

    amdahl_axis.annotate(
        f"Real: {real_speedup:.2f}x\n(N={num_cores} threads)",
        xy=(num_cores, real_speedup),
        xytext=(num_cores - 5, real_speedup + 1.5),
        arrowprops=dict(facecolor="black", shrink=0.05, width=1, headwidth=6),
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", fc="yellow", alpha=0.3),
    )

    amdahl_axis.set_title("Theoretical Amdahl's Law vs Real Experimental Speedup", fontsize=13)
    amdahl_axis.set_xlabel("Number of Threads / Cores (N)", fontsize=11)
    amdahl_axis.set_ylabel("Speedup (S)", fontsize=11)
    amdahl_axis.set_xticks(thread_range)
    amdahl_axis.grid(True, linestyle=":", alpha=0.6)
    amdahl_axis.legend(loc="upper left")
    

    figures.append(amdahl_figure)

    return figures


def main():
    start_time = time.perf_counter()

    dataframe = pd.read_csv(proteins)
    dataframe["sequence_length"] = dataframe["sequence"].str.len()

    data = dataframe[
        ["enzyme", "hydrofob"]
    ].to_numpy(dtype=np.float64)

    print(f"Rows read: {len(dataframe):,}")
    print("Calculating elbow values...")

    # CÁLCULO PARALELIZADO
    inertias = calculate_elbow_parallel(data, k_values)

    optimal_k = choose_optimal_k(k_values, inertias)

    print(f"Chosen optimal k: {optimal_k}")
    print("Running final K-means clustering...")

    labels, centroids, final_inertia, final_iterations = kmeans(
        data,
        optimal_k,
    )

    dataframe["cluster"] = labels

    cluster_id, maximum_length, average_length = (
        find_longest_sequence_cluster(dataframe)
    )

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

    print(
        "Execution time (threading, task parallelism): "
        f"{execution_time:.4f} seconds"
    )

    figures = create_plots(
        k_values,
        inertias,
        optimal_k,
        dataframe,
        labels,
        centroids,
        execution_time
    )

    for figure in figures:
        figure.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
