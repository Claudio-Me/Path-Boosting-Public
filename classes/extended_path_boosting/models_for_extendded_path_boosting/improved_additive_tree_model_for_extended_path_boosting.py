import matplotlib.pyplot as plt
import pandas as pd
import warnings
from classes.extended_boosting_matrix import ExtendedBoostingMatrix
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error
from sklearn import tree
import numpy as np
from settings_for_extended_pattern_boosting import SettingsExtendedPatternBoosting

class ImprovedAdditiveTreeModelForExtendedPathBosting:
    def __init__(self, settings:SettingsExtendedPatternBoosting):
        # we expect each model that is passed to have the following methods:
        # .fit
        # .predict
        # .refit
        # .get_model
        # .get_dump
        # .plot_tree

        self.settings = settings
        self.__last_train_prediction: pd.Series | None = None
        self.__last_test_prediction: pd.Series | None = None
        self.train_error = []
        self.test_error = []
        self.base_learners_list: list[DecisionTreeRegressor] = []
        self.considered_columns = []

    def fit(self, X, y, best_path, dict_of_interaction_constraints, eval_set=None, negative_gradient=None):
        # we assume y is the real target and we compute the negative gradient
        # note: in case eval_set is passed, we assume the first parameter is the training dataset.
        # create new base learner model

        columns_to_keep = dict_of_interaction_constraints[best_path]
        restricted_df = X[columns_to_keep]

        new_base_learner = DecisionTreeRegressor(**self.settings.base_tree_parameters)

        if len(self.base_learners_list) == 0:
            # it is the first time we fit it so we do not need to compute the neg gradient
            new_base_learner.fit(restricted_df, y)
            self.base_learners_list.append(new_base_learner)
            self.considered_columns.append(columns_to_keep)
            base_learner_prediction = self.settings.learning_rate * pd.Series(new_base_learner.predict(X[columns_to_keep]))
            self.__last_train_prediction = base_learner_prediction

            train_mse = mean_squared_error(y_true=y, y_pred=self.__last_train_prediction)
            self.train_error.append(train_mse)

            if eval_set is not None:
                # we assume eval_set[1][0] is the test dataset
                assert isinstance(eval_set[1][0], pd.DataFrame)
                base_learner_prediction = self.settings.learning_rate * pd.Series(
                    new_base_learner.predict(eval_set[1][0][columns_to_keep]))
                self.__last_test_prediction = base_learner_prediction

                test_mse = mean_squared_error(y_true=eval_set[1][1], y_pred=self.__last_test_prediction)
                self.test_error.append(test_mse)




        else:

            # compute the new target (we have to use zeroed_y - true_neg_gradient instead of just zeroed_y, more explained in paper)
            if negative_gradient is None:
                negative_gradient = self.__neg_gradient(y=y, y_hat=self.__last_train_prediction)
            new_y = pd.Series(negative_gradient)

            new_base_learner.fit(restricted_df, new_y)

            self.base_learners_list.append(new_base_learner)
            self.considered_columns.append(columns_to_keep)

            base_learner_prediction = self.settings.learning_rate * new_base_learner.predict(X[columns_to_keep])
            self.__last_train_prediction += base_learner_prediction

            train_mse = mean_squared_error(y_true=y, y_pred=self.__last_train_prediction)
            self.train_error.append(train_mse)

            if eval_set is not None:
                # we assume eval_set[1][0] is the test dataset
                assert isinstance(eval_set[1][0], pd.DataFrame)
                base_learner_prediction = self.settings.learning_rate * new_base_learner.predict(eval_set[1][0][columns_to_keep])
                self.__last_test_prediction += base_learner_prediction
                test_mse = mean_squared_error(y_true=eval_set[1][1], y_pred=self.__last_test_prediction)
                self.test_error.append(test_mse)

        return self

    def predict(self, X, **kwargs):
        prediction = []
        for i, base_learner in enumerate(self.base_learners_list):
            chosen_columns = self.considered_columns[i]
            base_learner_prediction = self.settings.learning_rate * base_learner.predict(X[chosen_columns], **kwargs)
            prediction.append(base_learner_prediction)

        return sum(prediction)

    def evaluate(self, X, y, **kwargs):
        prediction = self.predict(X, **kwargs)
        mse = mean_squared_error(y_true=y, y_pred=prediction)
        return mse

    def get_dump(self):
        warnings.warn("Get dump is note implemented for additive tree model")
        return None

    def get_model(self):
        return self.base_learners_list

    def plot_tree(self):
        for base_learner in self.base_learners_list:
            tree.plot_tree(base_learner)
            plt.show()

    @staticmethod
    def __neg_gradient(y, y_hat):
        return y - y_hat
