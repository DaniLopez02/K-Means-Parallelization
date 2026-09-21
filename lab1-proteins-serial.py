import time
import csv
import math
import random
import matplotlib.pyplot as plt
"""
 SCRIPT SUMMARY:
- STEP 1 (Data Loading): Reads 'proteins.csv' to extract (enzyme, hydrophobicity) 
  features and sequence lengths for every protein.

- STEP 2 (K-Means Engine): Assigns points to closest centroids via Euclidean 
  distance and recalculates centers using mean coordinates until convergence.

- STEP 3 (Optimal K): Runs K-Means for k=1 to 10 and uses perpendicular distance 
  to the WCSS line (Elbow Method) to pick the best k automatically.

- STEP 4 (Sequence Analysis): Identifies the longest protein sequence and 
  calculates the size and average sequence length of its assigned cluster.
"""

# STEP 1: LOAD AND PREPROCESS DATA
def load_dataset(filename="proteins.csv"):
    #Reads proteins.csv and extracts data"
    data = []          # Stores (enzyme, hydrofob) 
    full_records = []  # Stores full row data
    
    # Read CSV file using relative path
    with open(filename, mode='r', encoding='utf-8') as file:
        reader = csv.DictReader(file)
        
        for row in reader:
            protid = int(row['protid'])
            enzyme = float(row['enzyme'])
            hydrofob = float(row['hydrofob'])
            seq_len = len(row['sequence']) #we only get the length of each sequence
            
            # we get enzyme and hydrofob for the k-means algo
            data.append((enzyme, hydrofob))
            
            # Full rows recorded in a dictionary
            full_records.append({
                'protid': protid,
                'enzyme': enzyme,
                'hydrofob': hydrofob,
                'seq_len': seq_len
            })
            
    return data, full_records

# STEP 2: K-MEANS IMPLEMENTATION 

# Calculates Euclidean distance between two points, the  proteins and centroids
def euclidean_distance(p1, p2):
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

# Calculates the mean (x,y) for the cluster
def calculate_center_mean(group_points):
    sum_x = 0.0
    sum_y = 0.0
    for point in group_points:
        sum_x += point[0]
        sum_y += point[1]
    
    avg_x = sum_x / len(group_points)
    avg_y = sum_y / len(group_points)
    return (avg_x, avg_y)

def kmeans(data, k, max_iters=100):
    #random seed so results are reproducible
    random.seed(42)
    
    #  Pick k random initial centers from dataset
    centers = random.sample(data, k)
    
    for _ in range(max_iters):
        # Assign every point to its closest center
        group_assignments = []
        for point in data:
            distances = []
            
            # Calculate distance from the point to every center
            for center in centers:
                dist = euclidean_distance(point, center)
                distances.append(dist)
            
            # Find the minimum distance and its group index
            min_dist = min(distances)
            closest_group = distances.index(min_dist)
            
            # Save the assigned group
            group_assignments.append(closest_group)
        
        #  Recalculate centers as the average of each group
        new_centers = []
        
        for group_id in range(k):
            # Collect all points belonging to each group
            group_points = []
            for i in range(len(data)):
                if group_assignments[i] == group_id:
                    group_points.append(data[i])
            
            # If group has points, calculate mean X (enzyme) and mean Y (hydrofob)
            if len(group_points) > 0:
                mean_center = calculate_center_mean(group_points)
                new_centers.append(mean_center)
            else:
                # Keep old center if group is empty
                new_centers.append(centers[group_id])
        # Stop if centers dont change 
        if new_centers == centers:
            print("Iteration before limit,", _)
            break
            
        centers = new_centers

    #  Calculate total clustering error (WCSS / SSOM)
    total_error = 0.0
    for i, point in enumerate(data):
        assigned_center = centers[group_assignments[i]]
        total_error += (euclidean_distance(point, assigned_center)) ** 2
        
    return centers, group_assignments, total_error

# STEP 3: AUTOMATIC OPTIMAL K DETECTION (ELBOW METHOD)
def find_optimal_k(data, max_k=10):
    k_values = []
    wcss_list = []
    
    #  Run K-Means for k values from 1 to max_k and save WCSS errors
    for k in range(1, max_k + 1):
        _, _, error = kmeans(data, k)
        k_values.append(k)
        wcss_list.append(error)
        
    # Define the straight line from P1=(k_first, wcss_first) to P2=(k_last, wcss_last)
    x1 = k_values[0]
    y1 = wcss_list[0]
    x2 = k_values[-1]
    y2 = wcss_list[-1]
    
    # Line equation Ax + By + C = 0 coefficients
    A = y2 - y1
    B = x1 - x2
    C = (x2 * y1) - (x1 * y2)
    
    #  Calculate distance from each (k, wcss) point to the line
    max_distance = -1.0
    optimal_k = k_values[0]
    
    for i in range(len(k_values)):
        x0 = k_values[i]
        y0 = wcss_list[i]
        
        # Perpendicular distance formula to a line: |Ax0 + By0 + C| / sqrt(A^2 + B^2)
        distance = abs(A * x0 + B * y0 + C) / math.sqrt(A**2 + B**2)
        
        if distance > max_distance:
            max_distance = distance
            optimal_k = x0
            
    return optimal_k, k_values, wcss_list


#Find the cluster with the highest sequence length and compute its average sequence length
# STEP 4: ANALYZE LONGEST SEQUENCE CLUSTER
def analyze_longest_sequence_cluster(full_records, group_assignments):
    # 1. Find protein with the longest sequence in the whole dataset
    max_len = -1
    longest_protein_index = -1
    
    for i in range(len(full_records)):
        record = full_records[i]
        if record['seq_len'] > max_len:
            max_len = record['seq_len']
            longest_protein_index = i
            
    target_record = full_records[longest_protein_index]
    target_cluster = group_assignments[longest_protein_index]
    
    #  Collect all proteins belonging to the same cluster
    cluster_records = []
    for i in range(len(full_records)):
        if group_assignments[i] == target_cluster:
            cluster_records.append(full_records[i])
            
    # Calculate average sequence length in that cluster
    total_seq_len = 0
    for record in cluster_records:
        total_seq_len += record['seq_len']
        
    avg_seq_len = total_seq_len / len(cluster_records)
    
    return target_record, target_cluster, len(cluster_records), avg_seq_len


if __name__ == "__main__":
    # Start timer
    start_time = time.time()
    
    # Run Step 1: Load data
    data_points, dataset_records_dic = load_dataset("proteins.csv")
    
    # Run Step 3: Find optimal k automatically
    optimal_k, k_vals, wcss_vals = find_optimal_k(data_points, max_k=10)
    
    # Run Step 2: Final clustering with optimal k
    final_centers, final_group_assignments, final_error = kmeans(data_points, k=optimal_k)
    
    # Run Step 4: Sequence analysis
    longest_protein, cluster_id, cluster_size, avg_seq_len = analyze_longest_sequence_cluster(
        dataset_records_dic, final_group_assignments
    )
    
    # Stop timer
    end_time = time.time()
    
    # Print results
    print(f"[STEP 1 DONE] Loaded {len(data_points)} rows")
    print(f"[STEP 3 DONE] Automatically detected optimal k = {optimal_k}")
    print(f"[STEP 2 DONE] K-Means completed for k={optimal_k}")
    print(f"\n[STEP 4 DONE] Longest Sequence Analysis:")
    print(f" - Longest protein ID: {longest_protein['protid']}")
    print(f" - Max sequence length: {longest_protein['seq_len']}")
    print(f" - Assigned Cluster ID: {cluster_id}")
    print(f" - Total proteins in this cluster: {cluster_size}")
    print(f" - Average sequence length in this cluster: {avg_seq_len:.2f}")
    print(f"\nTotal execution time: {end_time - start_time:.4f} seconds")
