import os

os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"

import functools
import logging
import sys
import tracemalloc
from datetime import datetime
from multiprocessing.dummy import Pool as ThreadPool
import json

from classes.analysis_patternboosting import AnalysisPatternBoosting
from classes.analysis_wrapper_pattern_boosting import \
    AnalysisWrapperPatternBoosting
from classes.dataset import Dataset
# from pympler import asizeof
from classes.graph import GraphPB
from classes.pattern_boosting import PatternBoosting
from classes.testing.testing import Testing
from classes.wrapper_pattern_boosting import WrapperPatternBoosting
from data import data_reader
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


def scatter_plot_common_tuples(cyclic_paths, importance_cyclic_paths, sequential_paths, importance_sequential_paths,
                               y_min=None, y_max=None):
    # Identify common tuples
    print("cyclic path paths", len(set(cyclic_paths)))
    common_tuples = set(cyclic_paths).intersection(sequential_paths)

    print("len common tuples", len(common_tuples))
    print("common tuples", [tuple for tuple in common_tuples if len(tuple) <= 3])

    # Extract importance values for common tuples
    common_cyclic_importance = [importance_cyclic_paths[cyclic_paths.index(t)] for t in common_tuples]
    common_sequential_importance = [importance_sequential_paths[sequential_paths.index(t)] for t in common_tuples]

    # Filter out tuples with importance less than 0.00000001
    filtered_cyclic_importance = []
    filtered_sequential_importance = []
    for c_imp, s_imp in zip(common_cyclic_importance, common_sequential_importance):
        if 0.0 < c_imp <= 10 and 0 < s_imp <= 10:
            filtered_cyclic_importance.append(c_imp)
            filtered_sequential_importance.append(s_imp)
    print("len unfiltered cyclic", len(common_cyclic_importance))
    print("len filtered cyclic", len(filtered_cyclic_importance))

    # Find paths in cyclic_paths but not in sequential_paths
    unique_cyclic_paths = set(cyclic_paths) - set(sequential_paths)
    unique_sequential_paths = set(sequential_paths) - set(cyclic_paths)
    unique_cyclic_importance = [importance_cyclic_paths[cyclic_paths.index(t)] for t in unique_cyclic_paths if 0.0 < importance_cyclic_paths[cyclic_paths.index(t)] <= 100]
    unique_sequential_importance = [importance_sequential_paths[sequential_paths.index(t)] for t in unique_sequential_paths if 0.0 < importance_sequential_paths[sequential_paths.index(t)] <= 100]


    # Print the importance of unique cyclic paths
    print("Unique cyclic paths and their importance:")
    for path, importance in zip(unique_cyclic_paths, unique_cyclic_importance):
        print(f"Path: {path}, Importance: {importance}")

    # Calculate and print the total sum of their importance
    total_importance = sum(unique_cyclic_importance)
    print(f"Total importance of unique cyclic paths: {total_importance}")

    # Create scatter plot
    plt.figure(figsize=(10, 6))
    plt.scatter(filtered_cyclic_importance, filtered_sequential_importance, alpha=0.5)
    plt.title('Scatter Plot of Common Tuples Importance')
    plt.xlabel('Cyclic Paths Importance')
    plt.ylabel('Sequential Paths Importance')
    plt.grid(True)

    # Determine the min and max values for both axes
    min_value = min(min(filtered_cyclic_importance), min(filtered_sequential_importance))
    max_value = max(max(filtered_cyclic_importance), max(filtered_sequential_importance))

    # Ensure min_value and max_value are positive
    min_value = max(min_value, 5e-13)  # or any small positive number
    max_value = max(max_value, 1e-10)

    plt.xscale('log')
    plt.yscale('log')
    # Set the same scale for both x and y axes
    plt.gca().set_aspect('equal', adjustable='box')
    # Set the same limits for both x and y axes
    plt.xlim(min_value, max_value)
    plt.ylim(min_value, max_value)

    plt.show()


if __name__ == '__main__':

    load = True
    if load is True:
        location_cyclic = "/path/to/results/decision_tree_step_4500_max_path_length_5_uNatQ_graphs_gbtree_comparing_cyclic_vs_non_cyclic/wrapped_boosting/"
        location_sequential = "/path/to/results/decision_tree_step_30000_max_path_length_5_uNatQ_graphs_gbtree_classic_path_boost/"

        print("loading cyclic path boost")
        wrapper_pattern_boosting: WrapperPatternBoosting = data_reader.load_data(directory=location_cyclic,
                                                                                 filename="wrapper_pattern_boosting")
        print("loading sequential path boost")
        pattern_boosting: PatternBoosting = data_reader.load_data(directory=location_sequential,
                                                                  filename="pattern_boosting")

        # gets paths importance for cyclic path boosting
    out_tuple = wrapper_pattern_boosting.get_patterns_importance()  # get_normalized_patterns_importance , get_patterns_importance

    cyclic_paths: list[tuple] = out_tuple[0]
    importance_cyclic_paths: list[float] = out_tuple[1]

    assert len(importance_cyclic_paths) == len(cyclic_paths)

    # gets paths importance for path boosting
    importance_sequential_paths: list[
        float] = pattern_boosting.get_boosting_matrix_columns_importance_values()  # get_boosting_matrix_normalized_columns_importance_values ,get_boosting_matrix_columns_importance_values

    # importance_sequential_paths = [elem * pattern_boosting.get_dataset_dimension("training") for elem in importance_sequential_paths]

    sequential_paths: list[tuple] = pattern_boosting.get_boosting_matrix_header()
    assert len(importance_sequential_paths) == len(sequential_paths)
    # ------------------------------------------------------------------------------------------------------
    # Get the indices of the top 10 highest values
    top_10_indices = sorted(range(len(importance_sequential_paths)), key=lambda i: importance_sequential_paths[i],
                            reverse=True)[:10]

    # Get the top 10 highest values and their corresponding tuples
    top_10_values = [importance_sequential_paths[i] for i in top_10_indices]
    top_10_tuples = [sequential_paths[i] for i in top_10_indices]

    # Print the top 10 values with their corresponding tuples
    for i, (value, tuple_) in enumerate(zip(top_10_values, top_10_tuples), 1):
        print(f"Rank {i}: Importance Value = {value}, Tuple = {tuple_}")
    # -----------------------------------------------------------------------------------------------------------

    scatter_plot_common_tuples(cyclic_paths=cyclic_paths, importance_cyclic_paths=importance_cyclic_paths,
                               sequential_paths=sequential_paths,
                               importance_sequential_paths=importance_sequential_paths,
                               y_max=None)
