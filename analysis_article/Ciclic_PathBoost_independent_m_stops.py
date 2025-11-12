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
from jupiter_notebook_functions import *
from classes.wrapper_pattern_boosting import WrapperPatternBoosting
from data import data_reader
from data.load_dataset import load_dataset
from data.synthetic_dataset import SyntheticDataset
from settings import Settings
import os
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from analysis_article.set_default_settings import set_default_settings

logger = logging.getLogger(__name__)



def patience_cross_validation(list_test_error_sum, patience=20):
    overfitting_iteration = []
    for test_error_sum in list_test_error_sum:
        if test_error_sum is None:
            overfitting_iteration.append(None)
        else:
            overfitting_iteration.append(early_stopping(test_errors=test_error_sum, patience=int(patience)))

    return overfitting_iteration

def plot_model_test_error(n_base_models, model_test_error, model_test_error2=None):
    # Remove the first two values
    n= 10
    n_base_models = n_base_models[n:]
    model_test_error = model_test_error[n:]
    if model_test_error2 is not None:
        model_test_error2 = model_test_error2[n:]

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.plot(n_base_models, model_test_error, linestyle='-', color='b', linewidth=2, label='evaluate_test_dataset')
    if model_test_error2 is not None:
        ax.plot(n_base_models, model_test_error2[: len(n_base_models)], linestyle='-', color='r', linewidth=2, label='test_error computed during training')

    ax.set_title('Model Test Error', fontsize=16, fontweight='bold')
    ax.set_xlabel('Number of Base Models', fontsize=14)
    ax.set_ylabel('Test Error', fontsize=14)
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
    settings = set_default_settings()
    settings.dataset_name = "uNatQ_graphs"
    settings.generate_new_dataset = False
    settings.maximum_number_of_steps = 4500
    settings.max_path_length = 5
    patience = 80

    print("Dataset name: ", settings.dataset_name)



    dataset = load_dataset(settings=settings)

    train_dataset, test_dataset = data_reader.split_training_and_test(dataset, settings.test_size,
                                                                      random_split_seed=settings.random_split_test_dataset_seed)

    wrapper_pattern_boosting = WrapperPatternBoosting(metal_center_list=settings.considered_metal_centers,
                                                      settings=settings)
    wrapper_pattern_boosting.train(train_dataset, test_dataset=test_dataset)

    # Replace this path with the path to your file containing the overfitting iterations
    file_path = '/path/to/overfitting_iteration_patience_100.json'

    # Open and load the JSON file
    with open(file_path, 'r') as file:
        data = json.load(file)

    test_error_sum = data['cv_test_error_sum']
    m_stops = patience_cross_validation(test_error_sum, patience=patience)


    print("setting the m_stops, m_stops")
    print(m_stops)
    wrapper_pattern_boosting.set_m_stops(m_stops=m_stops, re_evaluate_test_error=True, re_evaluate_train_error=True)
    model_test_error = wrapper_pattern_boosting.evaluate_progression(test_dataset)
    n_base_models = wrapper_pattern_boosting.n_of_base_learners_per_step()

    # Plotting the model test error
    plot_model_test_error(n_base_models, model_test_error)
    plot_model_test_error(n_base_models, model_test_error, wrapper_pattern_boosting.test_error)

    # final_test_error = wrapper_pattern_boosting.get_wrapper_test_error()
    # print("len final test error", len(final_test_error))
    # final_test_error = final_test_error[-1]

    # print("final test error:\n", final_test_error)

    saving_location = data_reader.get_save_location(file_name="wrapper_pattern_boosting", file_extension=".pkl",
                                                    folder_relative_path='results', unique_subfolder=True,
                                                    settings=settings)

    print("Saving location:")
    print(saving_location)

    data_reader.save_data(wrapper_pattern_boosting, filename="wrapper_pattern_boosting", directory=saving_location,
                          settings=settings)
    print("Number of trained models: ", len(wrapper_pattern_boosting.get_trained_pattern_boosting_models()))

    synthetic_dataset = None
    if settings.save_analysis or settings.show_analysis:
        analysis = AnalysisWrapperPatternBoosting(wrapper_pattern_boosting=wrapper_pattern_boosting,
                                                  settings=settings, save=settings.save_analysis,
                                                  show=settings.show_analysis)
        analysis.plot_all_analysis(n=settings.n_of_paths_importance_plotted, synthetic_dataset=synthetic_dataset)
