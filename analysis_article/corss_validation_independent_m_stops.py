import os

# os.environ["MKL_NUM_THREADS"] = "2"
# os.environ["NUMEXPR_NUM_THREADS"] = "2"
# os.environ["OMP_NUM_THREADS"] = "2"

import sys

import numpy as np

sys.path.insert(0, "../")
from collections import Counter
from data.load_dataset import split_dataset_by_metal_centers
import multiprocessing as mp
import json

import matplotlib.pyplot as plt
from jupiter_notebook_functions import *
from analysis_article.set_default_settings import set_default_settings


def get_settings(dataset_name, maximum_number_of_steps):
    settings = set_default_settings()
    settings.unique_id_name = "classic_path_boost"
    settings.save_analysis = False
    settings.show_analysis = False
    settings.dataset_name = dataset_name  # "5k_synthetic_dataset" "5_k_selection_graphs"  "60k_dataset" "uNatQ_graphs"

    settings.maximum_number_of_steps = maximum_number_of_steps
    settings.wrapper_boosting = False

    return settings


def cross_validation_independent_m_stops(k_folds=5, patience=3, dataset_name="uNatQ_graphs",
                                         maximum_number_of_steps=None, use_wrapper_boosting=False, show_settings=True):
    settings = get_settings(dataset_name, maximum_number_of_steps)

    list_test_errors_cross_validation_list = []

    # launch cross validation
    print(settings.maximum_number_of_steps)
    settings.generate_new_dataset = False
    dataset = load_dataset(settings=settings)
    train_dataset, test_dataset = data_reader.split_training_and_test(dataset, settings.test_size,
                                                                      random_split_seed=settings.random_split_test_dataset_seed)

    # divide the dataset by metal centers
    list_of_datasets_divided_by_metal_centers = split_dataset_by_metal_centers(train_dataset,
                                                                               considered_metal_centers=settings.considered_metal_centers)

    '''
    problematic_metal_centers = [1, 3, 5, 6, 7, 9, 11, 13, 15, 16, 17, 38, 40, 41, 42]
    problematic_metal_centers = [1, 3, 5]
    list_of_datasets_divided_by_metal_centers = [
        dataset if i in problematic_metal_centers else None
        for i, dataset in enumerate(list_of_datasets_divided_by_metal_centers)
    ]
    '''

    # for each dataset train a model and find the best m stop for this model

    len_input = len(list_of_datasets_divided_by_metal_centers)

    length_datasets = [len(dataset.labels) if dataset is not None else 0 for dataset in
                       list_of_datasets_divided_by_metal_centers]

    input_for_parallelization = list(
        zip(list_of_datasets_divided_by_metal_centers, [None] * len_input, [settings] * len_input,
            [k_folds] * len_input, [settings.cross_validation_k_fold_seed] * len_input, [patience] * len_input))

    with mp.get_context("spawn").Pool(14) as pool:
        # mp.get_context("spawn").Pool(min(self.settings.max_number_of_cores, len(self.settings.considered_metal_centers)))
        # pool = mp.Pool(min(self.settings.max_number_of_cores, len(self.settings.considered_metal_centers)))
        array_of_outputs = pool.map(perform_cross_validation_parallelized, input_for_parallelization)

    list_overfitting_iterations = [0 for _ in range(len(settings.considered_metal_centers))]
    cv_test_error_sum = [0 for _ in range(len(settings.considered_metal_centers))]
    for i in range(len(array_of_outputs)):
        cv_test_error_sum[i] = array_of_outputs[i][4]
        if isinstance(cv_test_error_sum[i], np.ndarray):
            cv_test_error_sum[i] = cv_test_error_sum[i].tolist()
        list_overfitting_iterations[i] = array_of_outputs[i][0]
        if list_overfitting_iterations[i] is None:
            list_overfitting_iterations[i] = 0

    if show_settings is True:
        settings.print_principal_values()
    data_reader.save_data(data=list_test_errors_cross_validation_list, filename='test_errors_cross_validation_list',
                          directory='results/cross_validation', create_unique_subfolder=True)

    saving_location = data_reader.get_save_location(file_name="overfitting_iteration_patience_" + str(patience),
                                                    file_extension=".json",
                                                    folder_relative_path='results/cross_validation',
                                                    unique_subfolder=True, settings=settings)

    print(saving_location)
    print("list_overfitting_iterations:")
    print(list_overfitting_iterations)

    print("metal centers list ")
    print(settings.considered_metal_centers)
    data_to_save = {
        "list_overfitting_iterations": list_overfitting_iterations,
        "metal_centers_list": settings.considered_metal_centers,
        "cv_test_error_sum": cv_test_error_sum,
        "length_datasets": length_datasets
    }

    with open(saving_location, "w") as f:
        json.dump(data_to_save, f, indent=4)


def patience_cross_validation(list_test_error_sum, patience=20):
    overfitting_iteration = []
    for test_error_sum in list_test_error_sum:
        if test_error_sum is None:
            overfitting_iteration.append(None)
        else:
            overfitting_iteration.append(early_stopping(test_errors=test_error_sum, patience=int(patience)))

    return overfitting_iteration


def get_error_for_each_patience(list_test_error_sum, patience, observations_per_metal_center):
    overfitting_iterations = patience_cross_validation(list_test_error_sum, patience=patience)

    error_for_each_metal_center = [0 for _ in range(len(overfitting_iterations))]
    for metal_center_number, overfitting_iteration in enumerate(overfitting_iterations):
        if overfitting_iteration is None:
            error_for_each_metal_center[metal_center_number] = 0
        else:
            error_for_each_metal_center[metal_center_number] = list_test_error_sum[metal_center_number][
                overfitting_iteration]

            error_for_each_metal_center[metal_center_number] = error_for_each_metal_center[metal_center_number] * \
                                                               observations_per_metal_center[metal_center_number]

    return sum(error_for_each_metal_center), sum(elem if elem is not None else 0 for elem in overfitting_iterations)


def plot_error_vs_patience(error_vs_patience, number_of_iterations_vs_patience):
    patience = range(1, len(error_vs_patience) + 1)

    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(patience, error_vs_patience, c=number_of_iterations_vs_patience, cmap='viridis', marker='o')
    plt.colorbar(scatter, label='Number of Iterations')
    plt.title('Error vs Patience')
    plt.xlabel('Patience')
    plt.ylabel('Error')
    plt.grid(True)
    plt.show()


if __name__ == '__main__':
    k_folds = 5
    patience = 200
    dataset_name = "uNatQ_graphs"  # "5k_synthetic_dataset"  "5_k_selection_graphs"  "60k_dataset" "uNatQ_graphs"
    maximum_number_of_steps = int(20000)
    save_fig = True
    use_wrapper_boosting = False
    show_settings = True


    cross_validation_independent_m_stops(k_folds=k_folds,
                                         patience=patience,
                                         dataset_name=dataset_name,
                                         maximum_number_of_steps=maximum_number_of_steps,
                                         use_wrapper_boosting=use_wrapper_boosting, show_settings=show_settings)
    


    # get json location
    settings = get_settings(dataset_name, maximum_number_of_steps)
    saving_location = data_reader.get_save_location(file_name="overfitting_iteration_patience_" + str(100),
                                                    file_extension=".json",
                                                    folder_relative_path='results/cross_validation',
                                                    unique_subfolder=True, settings=settings)

    # --------------------------------------------------------------------------------------------------------------

    # load simulations
    with open(saving_location, 'r') as file:
        data = json.load(file)

    print(saving_location)

    # --------------------------------------------------------------------------------------------------------------

    # --------------------------------------------------------------------------------------------------------------
    # get m_stops for each metal centre:
    list_overfitting_iterations = data["list_overfitting_iterations"]
    considered_metal_centers = data["metal_centers_list"]

    assert len(list_overfitting_iterations) == len(considered_metal_centers)

    metal_centre_to_m_stops = dict(zip(considered_metal_centers, list_overfitting_iterations))
    print(f"{metal_centre_to_m_stops=}")
    # --------------------------------------------------------------------------------------------------------------

    test_error_sum = data['cv_test_error_sum']
    overfitting_iterations = patience_cross_validation(test_error_sum, patience=patience)
    print(overfitting_iterations)

    filtered_values = [elem for elem in overfitting_iterations if
                       elem is not None and elem > (maximum_number_of_steps - patience)]
    print(filtered_values)

    error_vs_patience = []
    number_of_iterations_vs_patience = []
    for patience in range(1, 200):
        error, number_of_iterations = get_error_for_each_patience(patience=patience, list_test_error_sum=test_error_sum,
                                                                  observations_per_metal_center=data['length_datasets'])
        error_vs_patience.append(error)
        number_of_iterations_vs_patience.append(number_of_iterations)

    plot_error_vs_patience(error_vs_patience=error_vs_patience,
                           number_of_iterations_vs_patience=number_of_iterations_vs_patience)
