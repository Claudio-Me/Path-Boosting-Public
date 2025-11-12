import functools
import os

import numpy as np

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


def plot_comparison_wrapper_vs_cyclic(n_base_models, cyclic_model_error, path_boost_error, title, horizontal_line=None, vertical_lines = None, y_limit=None, plot_comparison= False):
    # Remove the first n values
    n = 0

    index = next(i for i, value in enumerate(n_base_models) if value >= n)
    n_base_models = n_base_models[index:]
    cyclic_model_error = cyclic_model_error[index:]
    path_boost_error = path_boost_error[n:]

    print(path_boost_error[:50])

    fig, ax = plt.subplots(figsize=(12, 8))

    # Add the path_boost_error line
    if plot_comparison is True:
        label_sequential = "global PathBoost model"
    elif plot_comparison is False:
        label_sequential = "PathBoost"
    ax.plot(range(n + 1, len(path_boost_error) + n + 1), path_boost_error, linestyle='-', color='b', linewidth=2,
            label=label_sequential)

    if plot_comparison is True:
        ax.plot(n_base_models, cyclic_model_error, linestyle='-', color='tab:orange', linewidth=2, label='separate implementations of PathBoost')


    # Add horizontal line if specified
    if horizontal_line is not None and plot_comparison is False:
        ax.axhline(y=horizontal_line, color='g', linestyle='--', linewidth=2,
                   label='null model (only metal centres)')


    # Add vertical lines if specified
    if vertical_lines is not None and plot_comparison is False:
        for x in vertical_lines:
            ax.axvline(x=x, color='k', linestyle='--', linewidth=1)

    if y_limit is not None:
        ax.set_ylim(y_limit)

    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.set_xlabel('Iterations', fontsize=14)
    ax.set_ylabel('MSE', fontsize=14)
    ax.grid(True, which='both', linestyle='--', linewidth=0.5)

    # Force the X-axis to be integers
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    # Add a legend
    ax.legend(loc='best', fontsize=12)

    # Add a background color
    ax.set_facecolor('white')

    # Set Y-axis to logarithmic scale
    # ax.set_yscale('log')

    # Set major and minor locators for Y-axis
    # ax.yaxis.set_major_locator(ticker.LogLocator(base=10.0, numticks=10))
    # ax.yaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs=[2, 3, 5, 7], numticks=100))
    # ax.yaxis.set_minor_formatter(ticker.ScalarFormatter())

    plt.tight_layout()
    plt.show()

def plot_comparison_wrapper_vs_cyclic_deleteme(n_base_models, cyclic_model_error, path_boost_error, title, horizontal_line=None, vertical_lines = None, y_limit=None, plot_comparison= False):
    # Remove the first n values
    n = 0

    index = next(i for i, value in enumerate(n_base_models) if value >= n)
    n_base_models = n_base_models[index:]
    cyclic_model_error = cyclic_model_error[index:]
    path_boost_error = path_boost_error[n:]

    print(path_boost_error[:50])

    # Use ggplot style
    plt.style.use('ggplot')

    fig, ax = plt.subplots(figsize=(12, 8))



    ax.plot(range(n + 1, len(path_boost_error) + n + 1), path_boost_error   ,
            label="XGB paths length 1")
    ax.plot(range(n + 1, len(path_boost_error) + n + 1), path_boost_error,
            label="XGB paths length 4")

    ax.plot(range(n + 1, len(path_boost_error) + n + 1), path_boost_error,
            label="XGB all possible paths")


    ax.plot(range(n + 1, len(path_boost_error) + n + 1), path_boost_error,
            label="XGB PathBoost matrix after 2000 iterations")

    ax.plot(range(n + 1, len(path_boost_error) + n + 1), path_boost_error, linewidth=2,
            label="PathBoost")







    if y_limit is not None:
        ax.set_ylim(y_limit)

    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.set_xlabel('Iterations', fontsize=14)
    ax.set_ylabel('MSE', fontsize=14)
    ax.grid(True, which='both', linestyle='--', linewidth=0.5)

    # Force the X-axis to be integers
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    # Add a legend
    ax.legend(loc='best', fontsize=12)

    plt.tight_layout()
    plt.show()

def plot_cyclic_performances( path_boost_error, title, horizontal_line=None):
    # Remove the first n values
    n = 0


    path_boost_error = path_boost_error[n:]

    print(path_boost_error[:50])

    fig, ax = plt.subplots(figsize=(12, 8))


    # Add the path_boost_error line
    ax.plot(range(n + 1, len(path_boost_error) + n + 1), path_boost_error, linestyle='-', color='r', linewidth=2,
            label='PathBoost')

    # Add horizontal line if specified
    if horizontal_line is not None:
        ax.axhline(y=horizontal_line, color='g', linestyle='--', linewidth=2,
                   label='error using only metal centres')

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

    # Set Y-axis to logarithmic scale
    # ax.set_yscale('log')

    # Set major and minor locators for Y-axis
    # ax.yaxis.set_major_locator(ticker.LogLocator(base=10.0, numticks=10))
    # ax.yaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs=[2, 3, 5, 7], numticks=100))
    # ax.yaxis.set_minor_formatter(ticker.ScalarFormatter())

    plt.tight_layout()
    plt.show()

def compare_cyclic_with_sequential_path_boost(location_cyclic: str, location_sequential: str):
    # load the cyclic path boost
    print("loading cyclic path boost")
    wrapper_pattern_boosting: WrapperPatternBoosting = data_reader.load_data(directory=location_cyclic,
                                                                             filename="wrapper_pattern_boosting")

    print("loading sequential path boost")
    pattern_boosting: PatternBoosting = data_reader.load_data(directory=location_sequential,
                                                              filename="pattern_boosting")

    pattern_boosting_selected_paths = pattern_boosting.get_selected_paths_in_boosting_matrix()
    wrapper_pattern_boosting_selected_paths = wrapper_pattern_boosting.get_selected_paths()

    print(f"Number of selected paths in sequential path boost: {len(pattern_boosting_selected_paths)}")
    print(f"Number of selected paths in cyclic path boost: {len(wrapper_pattern_boosting_selected_paths)}")

    pattern_boosting_explored_paths = pattern_boosting.get_boosting_matrix_header()
    wrapper_pattern_boosting_explored_paths = wrapper_pattern_boosting.get_explored_paths()
    print(f"Number of explored paths in sequential path boost: {len(pattern_boosting_explored_paths)}")
    print(f"Number of explored paths in cyclic path boost: {len(wrapper_pattern_boosting_explored_paths)}")

    # get the training and test errors
    PatternBoosting_training_errors = pattern_boosting.train_error
    PatternBoosting_test_errors = pattern_boosting.test_error

    WrapperPatternBoosting_training_errors = wrapper_pattern_boosting.train_error
    WrapperPatternBoosting_test_errors = wrapper_pattern_boosting.test_error

    n_base_models = wrapper_pattern_boosting.n_of_base_learners_per_step()

    WrapperPatternBoosting_test_errors = WrapperPatternBoosting_test_errors[:len(n_base_models)]
    WrapperPatternBoosting_training_errors = WrapperPatternBoosting_training_errors[:len(n_base_models)]

    plot_cyclic_performances(path_boost_error=PatternBoosting_test_errors,title="Test Error", horizontal_line=0.0010290814813974814)

    plot_cyclic_performances(path_boost_error=np.sqrt(PatternBoosting_training_errors),title="Train Error", horizontal_line=0.0010249575105674494)

    plot_comparison_wrapper_vs_cyclic(n_base_models=n_base_models,
                                      cyclic_model_error=WrapperPatternBoosting_test_errors,
                                      path_boost_error=PatternBoosting_test_errors,
                                      title="Test Error",
                                      horizontal_line=0.0010290814813974814 ,#None,# 0.0010290814813974814
                                      vertical_lines=[ 15948 ], #[6677, 12229 , 15948, 18724, 26415 ],
                                      y_limit=(0, 0.002),
                                      plot_comparison=False)

    plot_comparison_wrapper_vs_cyclic_deleteme(n_base_models=n_base_models,
                                      cyclic_model_error=WrapperPatternBoosting_test_errors,
                                      path_boost_error=PatternBoosting_test_errors,
                                      title="Test Error",
                                      horizontal_line=None ,#None,# 0.0010290814813974814
                                      vertical_lines=[6677, 12229 , 15948, 18724, 26415 ], #[6677, 12229 , 15948, 18724, 26415 ],
                                      y_limit=(0, 0.002),
                                      plot_comparison=False)

    plot_comparison_wrapper_vs_cyclic(n_base_models=n_base_models,
                                      cyclic_model_error=WrapperPatternBoosting_training_errors,
                                      path_boost_error=np.sqrt(PatternBoosting_training_errors),
                                      title="Train Error Comparison",
                                      horizontal_line=0.0010249575105674494)

    print("done")





def report_number_of_explored_paths(location_cyclic: str, location_sequential: str):
    # load the cyclic path boost
    print("loading cyclic path boost")
    wrapper_pattern_boosting: WrapperPatternBoosting = data_reader.load_data(directory=location_cyclic,
                                                                             filename="wrapper_pattern_boosting")

    print("loading sequential path boost")
    pattern_boosting: PatternBoosting = data_reader.load_data(directory=location_sequential,
                                                              filename="pattern_boosting")

    pattern_boosting_explored_paths = pattern_boosting.get_boosting_matrix_header()
    wrapper_pattern_boosting_explored_paths = wrapper_pattern_boosting.get_explored_paths()

    print(f"Number of explored paths in sequential path boost: {len(pattern_boosting_explored_paths)}")
    print(f"Number of explored paths in cyclic path boost: {len(wrapper_pattern_boosting_explored_paths)}")

if __name__ == '__main__':
    location_cyclic = "/path/to/wrapped_boosting/"
    location_sequential = "/path/to//results/decision_tree_step_30000_max_path_length_5_uNatQ_graphs_gbtree_classic_path_boost/"

    compare_cyclic_with_sequential_path_boost(location_cyclic=location_cyclic, location_sequential=location_sequential)
