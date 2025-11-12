import os
from pathlib import Path

from settings_for_extended_pattern_boosting import SettingsExtendedPatternBoosting
import pickle as pkl
import json

def get_unique_folder_name(settings: SettingsExtendedPatternBoosting) -> str:
    folder_name = "model_"
    folder_name += settings.name_model
    folder_name += "_n_iterations_"
    folder_name += str(settings.n_estimators)
    folder_name += "_depth_"
    folder_name += str(settings.tree_depth)
    folder_name += "_lr_"
    folder_name += str(settings.learning_rate)
    folder_name += "_id_"
    folder_name += settings.unique_id

    return folder_name


def get_folder_for_extended_path_boosting_results(settings: SettingsExtendedPatternBoosting,
                                                  unique_folder: bool = True) -> str:
    saving_folder = os.path.dirname(os.path.realpath(__file__))
    saving_folder = os.path.dirname(saving_folder)
    saving_folder = os.path.dirname(saving_folder)
    saving_folder = os.path.dirname(saving_folder)
    saving_folder = os.path.join(saving_folder, "results", "extended_path_boosting")
    if unique_folder is True:
        unique_folder_name = get_unique_folder_name(settings)
        saving_folder = os.path.join(saving_folder, unique_folder_name)

    if not os.path.isdir(saving_folder):
        os.makedirs(saving_folder)
    return saving_folder


def save(variable, directory: str, file_name: str):
    if not os.path.exists(directory):
        os.makedirs(directory)
    with open(os.path.join(directory, file_name), 'wb') as f:
        pkl.dump(variable, f)


def save_to_json(dict, file_path: str):
    with open(file_path, 'w') as json_file:
        json.dump(dict, json_file, indent=4)
