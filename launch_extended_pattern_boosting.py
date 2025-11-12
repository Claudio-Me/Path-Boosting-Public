from fileinput import filename
import json
from classes.extended_path_boosting.extended_pattern_boosting import ExtendedPatternBoosting
from classes.wrapper_pattern_boosting import WrapperPatternBoosting
from settings_for_extended_pattern_boosting import SettingsExtendedPatternBoosting

from data import data_reader
from sklearn.model_selection import train_test_split
import networkx as nx
from classes.extended_path_boosting.utils import data_saving
import os
import classes.extended_path_boosting.analysis_extended_path_boosting as analysis_extended_path_boosting

if __name__ == '__main__':
    settings_extended_path_boosting = SettingsExtendedPatternBoosting()
    filename = "uNatQ_nx_graphs_subsample"
    # create the model that contains the boosting matrix
    if False:

        dataset_original_graphs = data_reader.load_dataset_from_binary(filename=filename)

        if settings_extended_path_boosting.convert_graph_to_undirected is True and filename != "uNatQ_nx_graphs_subsample":
            for graph in dataset_original_graphs:
                dataset_original_graphs = [nx.to_undirected(nx_graph) for nx_graph in dataset_original_graphs]

        directory = "/path/to/wrapped_boosting"

        wrapper_pattern_boosting: WrapperPatternBoosting = data_reader.load_data(directory=directory,
                                                                                 filename="wrapper_pattern_boosting")

        selected_paths = wrapper_pattern_boosting.get_selected_paths()

        train_list_graph_nx, test_list_graph_nx = train_test_split(dataset_original_graphs, test_size=0.2,
                                                                   random_state=0)

        extended_pattern_boosting = ExtendedPatternBoosting(train_data=train_list_graph_nx,
                                                            test_data=test_list_graph_nx,
                                                            selected_paths=selected_paths,
                                                            settings=SettingsExtendedPatternBoosting())

        data_reader.save_data(data=extended_pattern_boosting, filename='extended_path_boosting',
                              directory='extended_path_boosting', create_unique_subfolder=False)

        # save all the attributes
        if True:
            dict_of_interaction_constraints = extended_pattern_boosting.dict_of_interaction_constraints
            data_reader.save_data(data=dict_of_interaction_constraints,
                                  filename='dict_of_interaction_constraints',
                                  directory='extended_path_boosting', create_unique_subfolder=False)

            test_ebm_dataframe = extended_pattern_boosting.test_ebm_dataframe
            data_reader.save_data(data=test_ebm_dataframe, filename='test_ebm_dataframe',
                                  directory='extended_path_boosting', create_unique_subfolder=False)

            selected_paths = extended_pattern_boosting.selected_paths
            data_reader.save_data(data=selected_paths, filename='selected_paths',
                                  directory='extended_path_boosting', create_unique_subfolder=False)

            train_ebm_dataframe = extended_pattern_boosting.train_ebm_dataframe
            data_reader.save_data(data=train_ebm_dataframe, filename='train_ebm_dataframe',
                                  directory='extended_path_boosting', create_unique_subfolder=False)

            train_bm_df = extended_pattern_boosting.train_bm_df
            data_reader.save_data(data=train_bm_df, filename='train_bm_df',
                                  directory='extended_path_boosting', create_unique_subfolder=False)

            test_bm_df = extended_pattern_boosting.test_bm_df
            data_reader.save_data(data=test_bm_df, filename='test_bm_df',
                                  directory='extended_path_boosting', create_unique_subfolder=False)

    # load data
    if True:
        save_directory = data_reader.get_save_location(file_extension=".pkl",
                                                       file_name='dict_of_interaction_constraints',
                                                       folder_relative_path='extended_path_boosting',
                                                       unique_subfolder=False)
        dict_of_interaction_constraints = data_reader.load_data(directory=save_directory)

        save_directory = data_reader.get_save_location(file_extension=".pkl", file_name='test_ebm_dataframe',
                                                       folder_relative_path='extended_path_boosting',
                                                       unique_subfolder=False)
        test_ebm_dataframe = data_reader.load_data(directory=save_directory)

        save_directory = data_reader.get_save_location(file_extension=".pkl", file_name='selected_paths',
                                                       folder_relative_path='extended_path_boosting',
                                                       unique_subfolder=False)
        selected_paths = data_reader.load_data(directory=save_directory)

        save_directory = data_reader.get_save_location(file_extension=".pkl", file_name='train_ebm_dataframe',
                                                       folder_relative_path='extended_path_boosting',
                                                       unique_subfolder=False)
        train_ebm_dataframe = data_reader.load_data(directory=save_directory)

        save_directory = data_reader.get_save_location(file_extension=".pkl", file_name='train_bm_df',
                                                       folder_relative_path='extended_path_boosting',
                                                       unique_subfolder=False)
        train_bm_df = data_reader.load_data(directory=save_directory)

        save_directory = data_reader.get_save_location(file_extension=".pkl", file_name='test_bm_df',
                                                       folder_relative_path='extended_path_boosting',
                                                       unique_subfolder=False)
        test_bm_df = data_reader.load_data(directory=save_directory)

    learning_rate_list = sorted([0.05, 0.1, 0.2, 0.5, 1])
    learning_rate_list = sorted([0.1])
    tree_depth_list = sorted([2, 3, 5])
    tree_depth_list = sorted([3])
    best_test_error = 1000
    best_test_error_settings = None
    for learning_rate in learning_rate_list:
        for tree_depth in tree_depth_list:
            settings = SettingsExtendedPatternBoosting()
            settings.set_learning_rate(learning_rate)
            settings.n_estimators = int(2 / learning_rate)
            settings.set_tree_depth(tree_depth=tree_depth)
            extended_pattern_boosting: ExtendedPatternBoosting = ExtendedPatternBoosting(
                dict_of_interaction_constraints=dict_of_interaction_constraints,
                selected_paths=selected_paths, train_boosting_matrix=train_bm_df,
                test_boosting_matrix=test_bm_df, train_data=train_ebm_dataframe, test_data=test_ebm_dataframe,
                settings=settings)

            extended_pattern_boosting.fit()
            analysis_extended_path_boosting.training_results(extended_pattern_boosting)

            directory = data_saving.get_folder_for_extended_path_boosting_results(
                settings=settings, unique_folder=True)
            print(directory)
            data_saving.save(extended_pattern_boosting, directory=directory, file_name='extended_pattern_boosting')
            settings_for_extended_pattern_boosting = settings
            settings_for_extended_pattern_boosting.save_settings_to_json(
                file_path=os.path.join(directory, 'settings_for_extended_pattern_boosting.json'))
            results = {
                'min_test_error': min(extended_pattern_boosting.test_MSE),
                'min_train_error': min(extended_pattern_boosting.train_MSE),
                'test_MSE': extended_pattern_boosting.test_MSE,
                'train_MSE': extended_pattern_boosting.train_MSE,
            }
            data_saving.save_to_json(results, os.path.join(directory, 'results.json'))
            print(f"min test error = {min(extended_pattern_boosting.test_MSE)}")
            print(f"min train error = {min(extended_pattern_boosting.train_MSE)}")
            if best_test_error > min(extended_pattern_boosting.test_MSE):
                best_test_error = min(extended_pattern_boosting.test_MSE)
                best_test_error_settings = settings

    print(f"best test error = {best_test_error}")
    print(f"best test error settings = {best_test_error_settings}")

    directory = data_saving.get_folder_for_extended_path_boosting_results(
        settings=best_test_error_settings, unique_folder=False)
    best_results = {
        'best test error': best_test_error,
    }

    if os.path.exists(os.path.join(directory, 'best_results.json')):
        with open(os.path.join(directory, 'best_results.json')) as f:
            previous_best = json.load(f)
        if previous_best['best test error'] > best_test_error:
            best_test_error_settings.save_settings_to_json(os.path.join(directory, 'best_settings.json'))
            data_saving.save_to_json(best_results, os.path.join(directory, 'best_results.json'))
    else:
        best_test_error_settings.save_settings_to_json(os.path.join(directory, 'best_settings.json'))
        data_saving.save_to_json(best_results, os.path.join(directory, 'best_results.json'))
