import os

import sys

os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"

sys.path.insert(0, "../")

import numpy as np

from data.load_dataset import split_dataset_by_metal_centers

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
from data import load_dataset
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from settings import Settings


def plot_scatter_errors(cyclic_errors, sequential_errors, metal_centers, title):
    plt.figure(figsize=(10, 6))
    plt.scatter(cyclic_errors, sequential_errors, color='blue', label='Errors')
    plt.plot([min(cyclic_errors), max(cyclic_errors)], [min(cyclic_errors), max(cyclic_errors)], color='red',
             linestyle='--', label='y=x')
    plt.xlabel('separate PathBoost Models')
    plt.ylabel('global PathBoost Model')
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()
    plt.savefig(f'scatter_plot_{title}.png')


def plot_barplot_errors(cyclic_errors, sequential_errors, metal_centers, title):


    # Map atomic numbers to symbols
    atomic_number_to_name = {
        0: 'n', 1: 'H', 2: 'He', 3: 'Li', 4: 'Be', 5: 'B', 6: 'C', 7: 'N', 8: 'O', 9: 'F',
        10: 'Ne', 11: 'Na', 12: 'Mg', 13: 'Al', 14: 'Si', 15: 'P', 16: 'S', 17: 'Cl', 18: 'Ar',
        19: 'K', 20: 'Ca', 21: 'Sc', 22: 'Ti', 23: 'V', 24: 'Cr', 25: 'Mn', 26: 'Fe', 27: 'Co',
        28: 'Ni', 29: 'Cu', 30: 'Zn', 31: 'Ga', 32: 'Ge', 33: 'As', 34: 'Se', 35: 'Br', 36: 'Kr',
        37: 'Rb', 38: 'Sr', 39: 'Y', 40: 'Zr', 41: 'Nb', 42: 'Mo', 43: 'Tc', 44: 'Ru', 45: 'Rh',
        46: 'Pd', 47: 'Ag', 48: 'Cd', 49: 'In', 50: 'Sn', 51: 'Sb', 52: 'Te', 53: 'I', 54: 'Xe',
        55: 'Cs', 56: 'Ba', 57: 'La', 58: 'Ce', 59: 'Pr', 60: 'Nd', 61: 'Pm', 62: 'Sm', 63: 'Eu',
        64: 'Gd', 65: 'Tb', 66: 'Dy', 67: 'Ho', 68: 'Er', 69: 'Tm', 70: 'Yb', 71: 'Lu', 72: 'Hf',
        73: 'Ta', 74: 'W', 75: 'Re', 76: 'Os', 77: 'Ir', 78: 'Pt', 79: 'Au', 80: 'Hg', 81: 'Tl',
        82: 'Pb', 83: 'Bi', 84: 'Po', 85: 'At', 86: 'Rn', 87: 'Fr', 88: 'Ra', 89: 'Ac', 90: 'Th',
        91: 'Pa', 92: 'U', 93: 'Np', 94: 'Pu', 95: 'Am', 96: 'Cm', 97: 'Bk', 98: 'Cf', 99: 'Es',
        100: 'Fm', 101: 'Md', 102: 'No', 103: 'Lr', 104: 'Rf', 105: 'Db', 106: 'Sg', 107: 'Bh',
        108: 'Hs', 109: 'Mt', 110: 'Ds', 111: 'Rg', 112: 'Cn', 113: 'Nh', 114: 'Fl', 115: 'Mc',
        116: 'Lv', 117: 'Ts', 118: 'Og'
    }

    metal_centers_names = [atomic_number_to_name[m] for m in metal_centers]
    x = np.arange(len(metal_centers_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 8))

    bars1 = ax.bar(x - width/2, cyclic_errors, width, label='separate PathBoost Models')
    bars2 = ax.bar(x + width/2, sequential_errors, width, label='global PathBoost Model')

    ax.set_xlabel('Metal Centers')
    ax.set_ylabel('MSE')
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(metal_centers_names, rotation=45, ha='right')
    ax.legend()

    #ax.bar_label(bars1, padding=3)
    #ax.bar_label(bars2, padding=3)
    fig.tight_layout()
    plt.show()
    if title == "":
        tittle = "barplot_errors"
    plt.savefig(f'{title}.pdf')


def compare_cyclic_with_sequential_metal_center(location_cyclic: str, location_sequential: str):
    # load the cyclic path boost
    settings = Settings()
    print("loading cyclic path boost")
    wrapper_pattern_boosting: WrapperPatternBoosting = data_reader.load_data(directory=location_cyclic,
                                                                             filename="wrapper_pattern_boosting")

    print("loading sequential path boost")
    pattern_boosting: PatternBoosting = data_reader.load_data(directory=location_sequential,
                                                              filename="pattern_boosting")

    test_dataset = pattern_boosting.test_dataset
    train_dataset = pattern_boosting.training_dataset

    splitted_train_dataset_list = split_dataset_by_metal_centers(dataset=train_dataset,
                                                                 considered_metal_centers=settings.considered_metal_centers)
    splitted_test_dataset_list = load_dataset.split_dataset_by_metal_centers(dataset=test_dataset,
                                                                             considered_metal_centers=settings.considered_metal_centers)

    counter = 0
    total_datasets = len([dataset for dataset in splitted_train_dataset_list if dataset is not None])
    for i, dataset in enumerate(splitted_train_dataset_list):
        if dataset is not None:
            counter += 1
            print(f"Train dataset {counter}/{total_datasets} size: {len(dataset.get_graphs_list())}")


    cyclic_train_errors = []
    sequential_train_errors = []
    train_metal_centers = []
    for i, train_sub_dataset in enumerate(splitted_train_dataset_list):
        if train_sub_dataset is None:
            continue
        print(f"Evaluating train dataset number {i}/{len(splitted_train_dataset_list)}")
        cyclic_error = wrapper_pattern_boosting.evaluate(train_sub_dataset)
        sequential_error = pattern_boosting.evaluate(train_sub_dataset)
        cyclic_train_errors.append(cyclic_error)
        sequential_train_errors.append(sequential_error)
        train_metal_centers.append(settings.considered_metal_centers[i])

    cyclic_test_errors = []
    sequential_test_errors = []
    test_metal_centers = []
    for i, test_sub_dataset in enumerate(splitted_test_dataset_list):
        if test_sub_dataset is None:
            continue
        print(f"Evaluating train dataset number {i + 1}/{len(splitted_test_dataset_list)}")
        cyclic_error = wrapper_pattern_boosting.evaluate(test_sub_dataset)
        sequential_error = pattern_boosting.evaluate(test_sub_dataset)
        cyclic_test_errors.append(cyclic_error)
        sequential_test_errors.append(sequential_error)
        test_metal_centers.append(settings.considered_metal_centers[i])

    plot_scatter_errors(cyclic_test_errors, sequential_test_errors, settings.considered_metal_centers,
                        "")
    plot_barplot_errors(cyclic_test_errors, sequential_test_errors, metal_centers=test_metal_centers,
                        title="TEST MSE")

    plot_scatter_errors(cyclic_train_errors, sequential_train_errors, settings.considered_metal_centers,
                        title="Train MSE")
    plot_barplot_errors(cyclic_train_errors, sequential_train_errors, metal_centers=train_metal_centers,
                        title="Train MSE")


if __name__ == '__main__':
    location_cyclic = "/path/to/wrapped_boosting/"
    location_sequential = "/path/to/results/decision_tree_step_30000_max_path_length_5_uNatQ_graphs_gbtree_classic_path_boost/"

    compare_cyclic_with_sequential_metal_center(location_cyclic=location_cyclic, location_sequential=location_sequential)
