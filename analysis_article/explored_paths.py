m_stop = 15948

import sys

sys.path.insert(0, "../")
from classes.testing.testing import Testing
from classes.pattern_boosting import PatternBoosting
from data import data_reader
from classes.analysis_wrapper_pattern_boosting import AnalysisWrapperPatternBoosting
from settings import Settings
from data.synthetic_dataset import SyntheticDataset
from classes.analysis_patternboosting import AnalysisPatternBoosting
from classes.wrapper_pattern_boosting import WrapperPatternBoosting
import sys

import numpy as np

from classes.testing.testing import Testing
from classes.pattern_boosting import PatternBoosting
from data import data_reader
from classes.analysis_wrapper_pattern_boosting import AnalysisWrapperPatternBoosting
from settings import Settings
from data.synthetic_dataset import SyntheticDataset
from classes.enumeration.estimation_type import EstimationType
from data.synthetic_dataset import SyntheticDataset
from classes.analysis_patternboosting import AnalysisPatternBoosting
from data.load_dataset import load_dataset
from classes.dataset import Dataset
from classes.wrapper_pattern_boosting import WrapperPatternBoosting
# from pympler import asizeof
from classes.graph import GraphPB
import sys
from multiprocessing.dummy import Pool as ThreadPool
import functools
from set_default_settings import set_default_settings
import time  # <-- add this import

if __name__ == '__main__':
    # Testing()
    settings: Settings = set_default_settings()
    settings.generate_new_dataset = False  # True False
    settings.dataset_name = "60k_dataset"  # "5k_synthetic_dataset" "5_k_selection_graphs"  "60k_dataset"
    settings.wrapper_boosting = True  # True False
    settings.maximum_number_of_steps = 15948 #15948 # patience 15 :  6677 patience 2 1451
    settings.max_path_length = 6

    print("Number of CPU's: ", settings.max_number_of_cores)
    print("Dataset name: ", settings.dataset_name)

    dataset = load_dataset(settings=settings)

    train_dataset, test_dataset = data_reader.split_training_and_test(dataset, settings.test_size,
                                                                      random_split_seed=settings.random_split_test_dataset_seed)

    # wrapper pattern boosting:
    start_time = time.time()  # <-- start timing
    if settings.wrapper_boosting is True:
        settings.maximum_number_of_steps = int(settings.maximum_number_of_steps/30)
        wrapper_pattern_boosting: WrapperPatternBoosting = WrapperPatternBoosting(
            metal_center_list=settings.considered_metal_centers,
            settings=settings)
        wrapper_pattern_boosting.train(train_dataset, None)


    else:
        # pattern boosting
        pattern_boosting: PatternBoosting = PatternBoosting(settings=settings)
        pattern_boosting.training(train_dataset, None)

    elapsed_time = time.time() - start_time  # <-- end timing

    print(f"Elapsed training time: {elapsed_time:.2f} seconds")  # <-- print elapsed time

    if settings.wrapper_boosting is True:
        selected_paths = wrapper_pattern_boosting.get_selected_paths()
        explored_paths = wrapper_pattern_boosting.get_explored_paths()
        print
    else:
        # get the number of paths that have been explored

        selected_paths = pattern_boosting.boosting_matrix.get_selected_paths()
        explored_paths = pattern_boosting.boosting_matrix.get_header()

    print("Number of selected paths: ", len(selected_paths))
    print("Number of explored paths: ", len(explored_paths))