import json
from sklearn.tree import DecisionTreeRegressor
import xgboost as xgb

class SettingsExtendedPatternBoosting:
    def __init__(self):
        self.plot_analysis = True
        self.n_estimators = 500
        self.show_tree: bool = False
        self.xgb_verbose: bool = False
        self.name_model = 'custom_additive_model'  # 'additive_xgboost' 'xgboost' 'additive_tree' 'improved_additive_tree' 'custom_additive_model'
        self.convert_graph_to_undirected = True
        self.graph_label_variable: str = "target_tzvp_homo_lumo_gap"
        self.unique_id = "cross_validation"
        self.tree_depth = 4
        self.learning_rate = 0.1
        self.base_feature_selector = "tree"  # "xgb"  "tree"

        self.add_graph_attributes: bool = False  # it adds also general attributes from the graph not related to specific edges

        self.base_model_class = DecisionTreeRegressor # xgb.XGBRegressor  DecisionTreeRegressor


        self.base_model_parameters = {'n_estimators': 1,
                                    'max_depth': self.tree_depth,
                                    'learning_rate': self.learning_rate, #1
                                    "eval_metric": "rmse",
                                    "objective": 'reg:squarederror',  # None 'reg:squarederror'
                                    "reg_lambda": 0,
                                    "alpha": 0,
                                    "random_state": 0,
                                    'booster': 'gbtree',  # 'gbtree'  'gblinear'
                                    }

        self.base_model_parameters = {'max_depth': self.tree_depth,
                                      'random_state': 0,
                                      'splitter': 'best',
                                      'criterion': "squared_error",
                                      }



        self.main_xgb_parameters = {'n_estimators': 1,
                                    'max_depth': self.tree_depth,
                                    'learning_rate': self.learning_rate,
                                    "eval_metric": "rmse",
                                    "objective": 'reg:squarederror',  # None 'reg:squarederror'
                                    "reg_lambda": 0,
                                    "alpha": 0,
                                    "random_state": 0,
                                    'booster': 'gbtree',  # 'gbtree'  'gblinear'
                                    }

        self.choose_column_xgb_parameters = {'n_estimators': 1,
                                             'booster': 'gbtree',  # gbtree # gblinear
                                             'max_depth': 1,
                                             'learning_rate': 0.3,
                                             # "eval_metric": "rmse",
                                             "objective": 'reg:squarederror',
                                             "reg_lambda": 0,
                                             "alpha": 0,
                                             'random_state': 0,
                                             }
        self.choose_column_tree_parameters = {
            'max_depth': 1,
            'random_state': 0,
        }

        self.base_tree_parameters = {'max_depth': self.tree_depth,
                                     'random_state': 0,
                                     'splitter': 'best',
                                     'criterion': "squared_error",
                                     }

        # if self.main_xgb_parameters['booster'] == 'gblinear':
        # self.main_xgb_parameters['updater'] = 'coord_descent'  # shotgun
        # self.main_xgb_parameters['feature_selector'] = 'greedy'  # cyclic # greedy # thrifty
        # self.main_xgb_model_parameters['top_k'] = 1

        # else:
        # self.main_xgb_parameters['max_depth'] = 1
        # self.main_xgb_parameters['gamma'] = 0

    def __repr__(self):
        attrs = vars(self)
        return ', '.join(f"{key}={value!r}" for key, value in attrs.items())

    def save_settings_to_json(self, file_path: str):
        attributes = {key: value for key, value in self.__dict__.items() if not key == 'base_model_class'}
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(attributes, f, ensure_ascii=False, indent=4)

    def set_tree_depth(self, tree_depth: int):
        self.tree_depth = tree_depth
        self.main_xgb_parameters['max_depth'] = tree_depth
        self.base_tree_parameters['max_depth'] = tree_depth

    def set_learning_rate(self, learning_rate: float):
        self.learning_rate = learning_rate
        self.main_xgb_parameters['learning_rate'] = learning_rate
