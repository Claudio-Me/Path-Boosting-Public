import sys
import os
from collections import Counter

os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"

sys.path.insert(0, "../")
from jupiter_notebook_functions import *
from analysis_article.set_default_settings import set_default_settings
import matplotlib.pyplot as plt


def cross_validation(number_of_simulations=200, k_folds=5, scenario=1, patience=3, dataset_name="5k_synthetic_dataset",
                     noise_variance=0.2, maximum_number_of_steps=None,
                     save_fig=False, use_wrapper_boosting=None, show_settings=True, save_analysis=False, verbose = False):
    settings = set_default_settings()

    settings.verbose = verbose
    settings.noise_variance = noise_variance

    settings.scenario = scenario
    settings.set_scenario(scenario)

    settings.save_analysis = save_analysis
    settings.show_analysis = False
    settings.dataset_name = dataset_name  # "5k_synthetic_dataset" "5_k_selection_graphs"  "60k_dataset"
    if settings.dataset_name == "5k_synthetic_dataset":
        settings.generate_new_dataset = True
        fig_name = "test_error_cross_validation_scenario_" + str(settings.scenario)
    elif settings.dataset_name == "5_k_selection_graphs" or settings.dataset_name == "60k_dataset" or settings.dataset_name == "uNatQ_graphs":
        settings.generate_new_dataset = False
        fig_name = "test_error_cross_validation"
        settings.wrapper_boosting = True

    settings.wrapper_boosting = use_wrapper_boosting

    if (
            scenario == 1 or scenario == 2) and settings.dataset_name == "5k_synthetic_dataset":
        settings.wrapper_boosting = False
    elif scenario == 3 and settings.dataset_name == "5k_synthetic_dataset":
        settings.wrapper_boosting = True

    if maximum_number_of_steps is None:
        if scenario == 1:
            settings.maximum_number_of_steps = 80
        elif scenario == 2:
            settings.maximum_number_of_steps = 150
        elif scenario == 3:
            settings.maximum_number_of_steps = 350
    else:
        settings.maximum_number_of_steps = maximum_number_of_steps

    list_overfitting_iterations = []
    list_of_test_errors: list[list[float]] = []
    list_n_selected_paths = []
    list_oracle_test_error = []
    list_test_errors_cross_validation_list = []

    # launch cross validation
    for i in range(number_of_simulations):
        print("iteration number ", i)
        print(settings.maximum_number_of_steps)

        dataset = load_dataset(settings=settings)
        train_dataset, test_dataset = data_reader.split_training_and_test(dataset, settings.test_size,
                                                                          random_split_seed=settings.random_split_test_dataset_seed)
        if settings.dataset_name == "5k_synthetic_dataset":
            synthetic_dataset = SyntheticDataset(settings=settings)
            oracle_test_error = synthetic_dataset.oracle_model_evaluate(
                graphs_list=test_dataset.get_graphs_list(),
                labels=test_dataset.get_labels())

            list_oracle_test_error.append(oracle_test_error)

        overfitting_iteration, test_error, n_selected_paths, test_errors_cross_validation_list, test_error_sum = perform_cross_validation(
            train_dataset, test_dataset,
            settings=settings,
            k=k_folds,
            random_seed=settings.cross_validation_k_fold_seed,
            patience=patience)

        list_overfitting_iterations.append(overfitting_iteration)
        list_of_test_errors.append(test_error)
        list_n_selected_paths.append(n_selected_paths)
        list_test_errors_cross_validation_list.append(test_errors_cross_validation_list)

    if show_settings is True:
        settings.print_principal_values()
    data_reader.save_data(data=list_test_errors_cross_validation_list, filename='test_errors_cross_validation_list',
                          directory='results/cross_validation', create_unique_subfolder=True)

    saving_location = data_reader.get_save_location(file_name="overfitting_iteration", file_extension=".txt",
                                                    folder_relative_path='results/cross_validation',
                                                    unique_subfolder=True)
    print(f"{saving_location=}")
    with open(saving_location, "a") as f:
        print("max number of steps")
        print(settings.maximum_number_of_steps)

        print("average overfitting iteration:", file=f)
        print(np.average(list_overfitting_iterations), file=f)

        print("max overfitting iteration", file=f)
        print(max(list_overfitting_iterations), file=f)

        print("std overfitting iteration:", file=f)
        print(np.std(list_overfitting_iterations), file=f)

        print("average test error, standard error", file=f)
        final_test_error_list = []
        for array_test_error in list_of_test_errors:
            final_test_error_list.append(array_test_error[-1])

        print(np.average(final_test_error_list), np.std(final_test_error_list), file=f)
    if settings.dataset_name == "5k_synthetic_dataset":
        print('oracle test error')
        print(np.average(list_oracle_test_error), np.std(list_oracle_test_error))

        print('n_selected paths, standard error ')
        print(np.average(list_n_selected_paths), np.std(list_n_selected_paths))

    fig_name = data_reader.get_save_location(file_name=fig_name, file_extension=".pdf",
                                             folder_relative_path='results/cross_validation', unique_subfolder=True)
    plot_test_error_vs_iterations(list_of_test_errors, save_fig=save_fig, name_fig=fig_name)


def patience_cross_validation(file_path=None, patience_range=range(5, 100, 5)):
    if file_path is None:
        raise ValueError("file_path cannot be None")
    # list of np array, in which every row of the np array contains the test error for the i-th fold of the cross validation. each element of the list corespond to a different iteration of the cross validation (usually it is just 1 iteration, we use multiple iterations only in the case of synthetic dataset)
    try:
        list_test_errors_cross_validation_list: list = data_reader.load_data(directory=file_path)
    except FileNotFoundError:
        raise ValueError(f"file_path {file_path} does not exist")

    list_test_error_sum = [np.sqrt(np.sum(list_test_errors_cross_validation_list[i], axis=0))/20 for i in
                           range(len(list_test_errors_cross_validation_list))]



    overfitting_evolution = [[]] * len(list_test_error_sum)
    last_overfitting_iteration = 0
    for i, test_error_sum in enumerate(list_test_error_sum):
        for patience in patience_range:
            overfitting_iteration = early_stopping(test_errors=test_error_sum, patience=int(patience))
            overfitting_evolution[i].append(overfitting_iteration)
            if last_overfitting_iteration < overfitting_iteration:
                print(overfitting_iteration)
                last_overfitting_iteration = overfitting_iteration

    # get average value of each column
    overfitting_evolution = np.mean(np.array(overfitting_evolution), axis=0)
    plot_patience_overfitting_evolution(overfitting_evolution=overfitting_evolution, patience_range=patience_range,
                                        saving_location=os.path.dirname(file_path))

    for error_sum in list_test_error_sum:
        error_vs_patience(error_sum, patience_range=patience_range)
        plt.figure(figsize=(8, 5))
        plt.plot(error_sum)
        plt.xlabel('Index')
        plt.ylabel('Error Sum')
        plt.title('Plot of error_sum')
        plt.grid(True)
        plt.show()



    return overfitting_evolution


def error_vs_patience(test_error_sum, patience_range=range(70, 300, 5)):
    error_for_each_patience = []
    overfitting_iterations = []
    for patience in patience_range:
        overfitting_iteration = early_stopping(test_errors=test_error_sum, patience=int(patience))

        if overfitting_iteration is None:
            overfitting_iteration = 0

        overfitting_iterations.append(overfitting_iteration)
        error_for_each_patience.append(test_error_sum[overfitting_iteration])

    plot_error_vs_patience(error_for_each_patience=error_for_each_patience,
                           overfitting_iterations=overfitting_iterations, patience_range=patience_range)

    tmp_lats_error= np.inf
    for i, test_error_sum in enumerate(error_for_each_patience):
        if tmp_lats_error > error_for_each_patience[i]:
            tmp_lats_error = error_for_each_patience[i]
            print(f"test error {i}: {error_for_each_patience[i]}, overfitting iteration {overfitting_iterations[i]}, patience {patience_range[i]}")

    for i, error in enumerate(error_for_each_patience):
        if patience_range[i] in [2, 15, 50, 100, 200,450]:

            print(f"Patience {patience_range[i]}: Error {error}, Overfitting Iteration {overfitting_iterations[i]}")


def plot_error_vs_patience(error_for_each_patience, overfitting_iterations, patience_range):
    """
    Plots error_for_each_patience vs. patience_range and color-codes points
    based on overfitting_iterations.
    """


    plt.figure(figsize=(8, 5))
    scatter_plot = plt.scatter(
        patience_range,
        error_for_each_patience,
        c=overfitting_iterations,
        cmap='viridis'
    )
    plt.colorbar(scatter_plot, label='Iteration')
    plt.xlabel('Patience')
    plt.ylabel('Error')
    plt.title('Error vs Patience')
    plt.grid(True)
    # Increase density of x-axis ticks
    plt.xticks(np.arange(min(patience_range)-1, max(patience_range)+5, 50))

    plt.show()


# uncomment to use the file as a script
if __name__ == '__main__':
    number_of_simulations = 1
    k_folds = 5
    patience = 100
    dataset_name = "uNatQ_graphs"  # "5k_synthetic_dataset"  "5_k_selection_graphs"  "60k_dataset"
    scenario = 3  # used only in the case dataset_name is "5k_synthetic_dataset"
    noise_variance = 0.2
    maximum_number_of_steps = 3000
    save_fig = True
    use_wrapper_boosting = False
    show_settings = True
    save_analysis = True
    verbose = False

    '''
    cross_validation(number_of_simulations=number_of_simulations, k_folds=k_folds, scenario=scenario, patience=patience,
                     dataset_name=dataset_name, noise_variance=noise_variance,
                     maximum_number_of_steps=maximum_number_of_steps, save_fig=save_fig,
                     use_wrapper_boosting=use_wrapper_boosting, show_settings=show_settings,
                     save_analysis=save_analysis,verbose = verbose)

    '''

    file_path = "/path/to/results/cross_validation/decision_tree_step_1000_max_path_length_6_uNatQ_graphs_gbtree_comparing_cyclic_vs_non_cyclic/wrapped_boosting/test_errors_cross_validation_list.pkl"

    patience_cross_validation(
        file_path=file_path, patience_range=range(1, 500, 1))



