import functools
import os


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
import numpy as np



def plot_comparison_wrapper_vs_cyclic(n_base_models, cyclic_model_error, path_boost_error_from_cyclic, title, original_path_boost_error=None):
    # Remove the first n values
    n = 130

    index = next(i for i, value in enumerate(n_base_models) if value >= n)
    n_base_models = n_base_models[index:]
    cyclic_model_error = cyclic_model_error[index:]
    path_boost_error_from_cyclic = path_boost_error_from_cyclic[n:]

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.plot(n_base_models, cyclic_model_error, linestyle='-', color='b', linewidth=2, label='Cyclic PathBoost Error')

    # Add the path_boost_error_from_cyclic line
    ax.plot(range(n + 1, len(path_boost_error_from_cyclic) + n + 1), path_boost_error_from_cyclic, linestyle='-', color='r', linewidth=2,
            label='Sequential PathBoost Error computed from cyclic model')

    # Add the original_path_boost_error line if provided
    if original_path_boost_error is not None:
        original_path_boost_error = original_path_boost_error[n:]
        ax.plot(range(n + 1, len(original_path_boost_error) + n + 1), original_path_boost_error, linestyle='-', color='g', linewidth=2,
                label='Original PathBoost Error')

    # Add a dashed vertical line at x = 6225
    ax.axvline(x=6225, color='k', linestyle='--', linewidth=1, label='x = 6225')

    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.set_xlabel('Number of Base Models', fontsize=14)
    ax.set_ylabel('MSE', fontsize=14)
    ax.grid(True, which='both', linestyle='--', linewidth=0.5)

    # Force the X-axis to be integers
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    # Add a legend
    ax.legend(loc='best', fontsize=12)

    # Add a background color
    ax.set_facecolor('#f2f2f2')

    plt.tight_layout()
    plt.show()



def plot_error(path_boost_error_from_cyclic, title):
    """Plots the sequential PathBoost error."""
    # Remove the first n values
    n = 130
    path_boost_error_from_cyclic = path_boost_error_from_cyclic[n:]

    fig, ax = plt.subplots(figsize=(12, 8))
    # Plot the path_boost_error_from_cyclic line
    ax.plot(range(n + 1, len(path_boost_error_from_cyclic) + n + 1), path_boost_error_from_cyclic, linestyle='-', color='b', linewidth=2,
            label='Sequential PathBoost Error computed from cyclic model')

    # Add a dashed vertical line at x = 6225
    ax.axvline(x=6225, color='k', linestyle='--', linewidth=1, label='x = 6225')

    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.set_xlabel('Number of Base Models', fontsize=14)
    ax.set_ylabel('MSE', fontsize=14)
    ax.grid(True, which='both', linestyle='--', linewidth=0.5)

    # Force the X-axis to be integers
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    # Add a legend
    ax.legend(loc='best', fontsize=12)

    # Add a background color
    ax.set_facecolor('#f2f2f2')

    plt.tight_layout()
    plt.show()



if __name__ == '__main__':

    load = True
    if load is True:
        location_cyclic = "/path/to/wrapped_boosting/"
        #location_cyclic = "/path/to/wrapped_boosting/"

        location_sequential = "/path/to/decision_tree_step_30000_max_path_length_5_uNatQ_graphs_gbtree_classic_path_boost/"

        print("loading cyclic path boost")
        wrapper_pattern_boosting: WrapperPatternBoosting = data_reader.load_data(directory=location_cyclic,
                                                                                 filename="wrapper_pattern_boosting")
        print("loading sequential path boost")
        pattern_boosting: PatternBoosting = data_reader.load_data(directory=location_sequential,
                                                                  filename="pattern_boosting")


    else:
        # train wrapper path boost
        pass

    # get the train and test error for each model



    # plot the results

    WrapperPatternBoosting_training_errors = wrapper_pattern_boosting.train_error
    WrapperPatternBoosting_test_errors = wrapper_pattern_boosting.test_error
    sequential_train_error = pattern_boosting.train_error
    sequential_test_error = pattern_boosting.test_error

    print("sequential train error ",len(sequential_train_error))

    n_base_models = wrapper_pattern_boosting.n_of_base_learners_per_step()

    WrapperPatternBoosting_test_errors = WrapperPatternBoosting_test_errors[:len(n_base_models)]
    WrapperPatternBoosting_training_errors = WrapperPatternBoosting_training_errors[:len(n_base_models)]
    PatternBoosting_training_errors = pattern_boosting.train_error
    PatternBoosting_test_errors = pattern_boosting.test_error


    WrapperPatternBoosting_training_errors = [np.sqrt(err) for err in WrapperPatternBoosting_training_errors]
    sequential_train_error = [np.sqrt(err) for err in sequential_train_error]
    PatternBoosting_training_errors = [np.sqrt(err) for err in PatternBoosting_training_errors]

    plot_comparison_wrapper_vs_cyclic(n_base_models=n_base_models,
                                      cyclic_model_error=WrapperPatternBoosting_training_errors,
                                      path_boost_error_from_cyclic=sequential_train_error,
                                      original_path_boost_error=PatternBoosting_training_errors,
                                      title="Train Error Comparison")

    plot_comparison_wrapper_vs_cyclic(n_base_models=n_base_models,
                                      cyclic_model_error=WrapperPatternBoosting_test_errors,
                                      path_boost_error_from_cyclic=sequential_test_error,
                                      original_path_boost_error=PatternBoosting_test_errors,
                                      title="Test Error Comparison")

    plot_error(
        path_boost_error_from_cyclic=PatternBoosting_test_errors,
        title="Test Error Path Boost")



