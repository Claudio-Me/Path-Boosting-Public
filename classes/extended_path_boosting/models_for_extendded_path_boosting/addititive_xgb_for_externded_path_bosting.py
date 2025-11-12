import xgboost as xgb
import matplotlib.pyplot as plt
import pandas as pd
from classes.extended_boosting_matrix import ExtendedBoostingMatrix
from sklearn.metrics import mean_squared_error
from settings_for_extended_pattern_boosting import SettingsExtendedPatternBoosting


class AdditiveXgbForExtendedPathBosting:
    def __init__(self, settings: SettingsExtendedPatternBoosting):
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
        self.base_learners_list: list[xgb.XGBRegressor] = []
        self.tmp_train_mse = []
        self.tmp_test_mse = []

    def fit(self, X, y, best_path, dict_of_interaction_constraints, eval_set=None, negative_gradient=None):
        # we assume y is the real target and we compute the negative gradient
        # note: in case eval_set is passed, we assume the first parameter is the training dataset.
        # create new base learner model

        zeroed_x_df, zeroed_y = ExtendedBoostingMatrix.zero_all_elements_except_the_ones_referring_to_path(
            x_df=X, y=y, path=best_path, dict_of_interaction_constraints=dict_of_interaction_constraints)

        new_base_learner = xgb.XGBRegressor(**self.settings.main_xgb_parameters)

        if len(self.base_learners_list) == 0:
            # it is the first time we fit it so we do not need to compute the neg gradient
            new_base_learner.fit(zeroed_x_df, zeroed_y, eval_set=eval_set)
            self.base_learners_list.append(new_base_learner)
            base_learner_prediction = self.settings.learning_rate * pd.Series(new_base_learner.predict(X))
            self.__last_train_prediction = base_learner_prediction
            # -----------------------------------------------------------------------------------------------------------
            # debugging
            train_mse = mean_squared_error(y_true=y, y_pred=self.__last_train_prediction)
            self.tmp_train_mse.append(train_mse)
            # -----------------------------------------------------------------------------------------------------------

            # -----------------------------------------------------------------------------------------------------------
            # debugging
            if len(eval_set) >= 2:
                # we assume eval_set[1][0] is the test dataset
                base_learner_prediction = self.settings.learning_rate * pd.Series(
                    new_base_learner.predict(eval_set[1][0]))

                self.__last_test_prediction = base_learner_prediction
                test_mse = mean_squared_error(y_true=eval_set[1][1], y_pred=self.__last_test_prediction)
                self.tmp_test_mse.append(test_mse)
            # -----------------------------------------------------------------------------------------------------------




        else:

            # compute the new target (we have to use zeroed_y - true_neg_gradient instead of just zeroed_y, more explained in paper)
            if negative_gradient is None:
                negative_gradient = self.__neg_gradient(y=y, y_hat=self.__last_train_prediction)
            new_y = pd.Series(negative_gradient).loc[zeroed_y.index]

            new_base_learner = xgb.XGBRegressor(**self.settings.main_xgb_parameters)

            # -----------------------------------------------------------------------------------------------------------
            # debugging
            eval_set_new_labels = [list(item) for item in eval_set]
            eval_set_new_labels[0][1] = negative_gradient
            if len(eval_set_new_labels) >= 2:
                eval_set_new_labels[1][1] = self.__neg_gradient(y=eval_set_new_labels[1][1],
                                                                y_hat=self.__last_test_prediction)
            eval_set_new_labels = [tuple(item) for item in eval_set_new_labels]
            # -----------------------------------------------------------------------------------------------------------

            new_base_learner.fit(zeroed_x_df, new_y, eval_set=eval_set_new_labels)

            self.base_learners_list.append(new_base_learner)

            self.__last_train_prediction += self.settings.learning_rate * new_base_learner.predict(X)

            # -----------------------------------------------------------------------------------------------------------
            # debugging
            train_mse = mean_squared_error(y_true=y, y_pred=self.__last_train_prediction)
            self.tmp_train_mse.append(train_mse)
            # -----------------------------------------------------------------------------------------------------------

            # -----------------------------------------------------------------------------------------------------------
            # debugging
            if len(eval_set) >= 2:
                # we assume eval_set[1][0] is the test dataset
                self.__last_test_prediction += self.settings.learning_rate * new_base_learner.predict(eval_set[1][0])
                test_mse = mean_squared_error(y_true=eval_set[1][1], y_pred=self.__last_test_prediction)
                self.tmp_test_mse.append(test_mse)
            # -----------------------------------------------------------------------------------------------------------

        # add the errors
        self.train_error.append(pow(new_base_learner.evals_result()['validation_0']['rmse'][-1], 2))

        if len(eval_set) >= 2:
            # if the test dataset is in the eval set
            self.test_error.append(pow(new_base_learner.evals_result()['validation_1']['rmse'][-1], 2))

        return self

    def predict(self, X, **kwargs):
        prediction = []
        for base_learner in self.base_learners_list:
            prediction.append(self.settings.learning_rate * base_learner.predict(X, **kwargs))

        return sum(prediction)

    def get_dump(self):

        return [base_learner.get_booster().get_dump() for base_learner in self.base_learners_list]

    def get_model(self):
        return self.base_learners_list

    def plot_tree(self):
        for base_learner in self.base_learners_list:
            xgb.plot_tree(base_learner.get_booster())
            plt.show()

    @staticmethod
    def __neg_gradient(y, y_hat):
        return y - y_hat
