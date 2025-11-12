import functools
import os

import numpy as np

from classes.decision_tree_model import DecisionTreeModel

os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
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

from sklearn.tree import _tree

def get_first_splitting_points(base_learners_list):
    first_splitting_points = []
    for tree in base_learners_list:
        tree_ = tree.tree_
        feature = tree_.feature[0]
        threshold = tree_.threshold[0]
        first_splitting_points.append((feature, threshold))
    return first_splitting_points



def base_learners_analysis( location_sequential: str):

    print("loading sequential path boost")
    pattern_boosting: PatternBoosting = data_reader.load_data(directory=location_sequential,
                                                              filename="pattern_boosting")

    wrapper_base_learners: DecisionTreeModel= pattern_boosting.model

    base_learners_list = wrapper_base_learners.base_learners_list


    limit = 100
    plot_first_splitting_points(base_learners_list=base_learners_list, limit=limit)
    plot_first_splitting_points_smoothed(base_learners_list=base_learners_list, limit = limit, window_size=5)


def plot_first_splitting_points(base_learners_list, limit=None):
    if limit is not None:
        base_learners_list = base_learners_list[:limit]
    first_splitting_points = get_first_splitting_points(base_learners_list)
    thresholds = [int(np.floor(threshold)) for feature, threshold in first_splitting_points]
    positions = list(range(len(base_learners_list)))

    plt.figure(figsize=(10, 6))
    plt.plot(positions, thresholds, marker='o', linestyle='-', color='b')
    plt.xlabel('N Base Learners')
    plt.ylabel('Splitting Point Threshold')
    plt.title('Splitting Point Threshold vs n Base Learners')
    plt.grid(True)
    plt.show()

def moving_average(data, window_size):
    return np.convolve(data, np.ones(window_size)/window_size, mode='valid')

def plot_first_splitting_points_smoothed(base_learners_list, limit=None, window_size=5):
    if limit is not None:
        base_learners_list = base_learners_list[:limit]
    first_splitting_points = get_first_splitting_points(base_learners_list)
    thresholds = [int(np.floor(threshold)) for feature, threshold in first_splitting_points]
    positions = list(range(len(base_learners_list)))

    # Apply moving average to smooth the thresholds
    smoothed_thresholds = moving_average(thresholds, window_size)
    smoothed_positions = positions[:len(smoothed_thresholds)]

    plt.figure(figsize=(10, 6))
    plt.plot(smoothed_positions, smoothed_thresholds, marker='o', linestyle='-', color='b')
    plt.xlabel('N Base Learners')
    plt.ylabel('Splitting Point Threshold (Rounded Down)')
    plt.title('Splitting Point Threshold vs N Base Learners (Smoothed)')
    plt.grid(True)
    plt.show()


if __name__ == '__main__':



    location_sequential = "/path/to/results/decision_tree_step_30000_max_path_length_5_uNatQ_graphs_gbtree_classic_path_boost/"

    base_learners_analysis( location_sequential=location_sequential)
