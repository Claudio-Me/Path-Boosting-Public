import matplotlib.pyplot as plt
import pandas as pd
import warnings
from sklearn.metrics import mean_squared_error
from settings_for_extended_pattern_boosting import SettingsExtendedPatternBoosting
import numpy as np


class AdditiveModelWrapper:
    def __init__(self, settings: SettingsExtendedPatternBoosting):
        # model class will have an interface
        # TODO add the interface
        self.settings = settings
        self.__last_train_prediction: pd.Series | None = None
        self.__last_test_prediction: pd.Series | None = None
        self.train_error = []
        self.test_error = []
        self.base_learners_list: list = []
        self.considered_columns = []
        self.BaseModelClass = settings.base_model_class

        # -----------------------------------------------------------------------------------------------------------
        self.base_learners_with_no_mean = []
        self.last_train_prediction_with_no_mean: pd.Series | None = None
        self.__last_test_prediction_with_no_mean: pd.Series | None = None
        self.train_error_with_no_mean = []
        self.test_error_with_no_mean = []

        self.base_learners_list_with_no_own_mean = []
        self.__last_train_prediction_with_no_own_mean: pd.Series | None = None
        self.__last_test_prediction_with_no_own_mean: pd.Series | None = None
        self.train_error_with_no_own_mean = []
        self.test_error_with_no_own_mean = []
        self.y_mean_with_no_own_mean_list = []

        self.base_learners_list_with_no_bl_mean = []
        self.__last_train_prediction_with_no_bl_mean: pd.Series | None = None
        self.__last_test_prediction_with_no_bl_mean: pd.Series | None = None
        self.train_error_with_no_bl_mean = []
        self.test_error_with_no_bl_mean = []

        # -----------------------------------------------------------------------------------------------------------

    def fit(self, X, y, best_path, dict_of_interaction_constraints, eval_set=None, negative_gradient=None):
        columns_to_keep = dict_of_interaction_constraints[best_path]
        restricted_df = X[columns_to_keep]
        new_base_learner = self.BaseModelClass(**self.settings.base_model_parameters)

        # -----------------------------------------------------------------------------------------------------------
        new_base_learner_with_no_average = self.BaseModelClass(**self.settings.base_model_parameters)
        new_base_learner_with_no_own_mean = self.BaseModelClass(**self.settings.base_model_parameters)
        new_base_learner_with_no_bl_mean = self.BaseModelClass(**self.settings.base_model_parameters)
        # -----------------------------------------------------------------------------------------------------------

        self.trained_ = True

        if len(self.base_learners_list) == 0:
            # it is the first time we fit it so we do not need to compute the neg gradient

            # -----------------------------------------------------------------------------------------------------------
            new_base_learner_with_no_average.fit(restricted_df, y - y.mean())
            self.base_ = y.mean()
            self.base_learners_with_no_mean.append(new_base_learner_with_no_average)
            new_base_learner_with_no_average_prediction = self.base_ + self.settings.learning_rate * pd.Series(
                new_base_learner_with_no_average.predict(restricted_df))
            self.last_train_prediction_with_no_mean = new_base_learner_with_no_average_prediction
            self.train_error_with_no_mean.append(
                mean_squared_error(y_true=y, y_pred=self.last_train_prediction_with_no_mean))

            new_base_learner_with_no_own_mean.fit(restricted_df, y)
            self.base_learners_list_with_no_own_mean.append(new_base_learner_with_no_own_mean)
            base_learner_with_no_own_mean_prediction = (pd.Series(new_base_learner_with_no_own_mean.predict(
                restricted_df)) - y.mean()) * self.settings.learning_rate + y.mean()
            self.__last_train_prediction_with_no_own_mean = base_learner_with_no_own_mean_prediction
            self.y_mean_with_no_own_mean_list.append(y.mean())
            self.train_error_with_no_own_mean.append(
                mean_squared_error(y_true=y, y_pred=self.__last_train_prediction_with_no_own_mean))

            new_base_learner_with_no_bl_mean.fit(restricted_df, y)
            new_base_learner_with_no_bl_prediction = pd.Series(new_base_learner_with_no_bl_mean.predict(restricted_df))
            self.base_learners_list_with_no_bl_mean.append(new_base_learner_with_no_bl_mean)
            base_learner_with_no_bl_mean_prediction = (
                                                              new_base_learner_with_no_bl_prediction - new_base_learner_with_no_bl_prediction.mean()) * self.settings.learning_rate + new_base_learner_with_no_bl_prediction.mean()
            self.__last_train_prediction_with_no_bl_mean = base_learner_with_no_bl_mean_prediction
            self.train_error_with_no_bl_mean.append(
                mean_squared_error(y_true=y, y_pred=self.__last_train_prediction_with_no_bl_mean))

            # -----------------------------------------------------------------------------------------------------------

            new_base_learner.fit(restricted_df, y)
            self.base_learners_list.append(new_base_learner)
            self.considered_columns.append(columns_to_keep)
            base_learner_prediction = self.settings.learning_rate * pd.Series(
                new_base_learner.predict(X[columns_to_keep]))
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

                # -----------------------------------------------------------------------------------------------------------
                new_base_learner_with_no_average_prediction = self.base_ + self.settings.learning_rate * pd.Series(
                    new_base_learner_with_no_average.predict(eval_set[1][0][columns_to_keep]))
                self.__last_test_prediction_with_no_mean = new_base_learner_with_no_average_prediction
                self.test_error_with_no_mean.append(
                    mean_squared_error(y_true=eval_set[1][1], y_pred=self.__last_test_prediction_with_no_mean))

                base_learner_with_no_own_mean_prediction = (pd.Series(new_base_learner_with_no_own_mean.predict(
                    eval_set[1][0][columns_to_keep])) - y.mean()) * self.settings.learning_rate + y.mean()
                self.__last_test_prediction_with_no_own_mean = base_learner_with_no_own_mean_prediction
                self.test_error_with_no_own_mean.append(
                    mean_squared_error(y_true=eval_set[1][1], y_pred=self.__last_test_prediction_with_no_own_mean))

                no_bl_mean_test_prediction = pd.Series(
                    new_base_learner_with_no_bl_mean.predict(eval_set[1][0][columns_to_keep]))
                no_bl_mean_test_prediction = (
                                                                      no_bl_mean_test_prediction - no_bl_mean_test_prediction.mean()) * self.settings.learning_rate + no_bl_mean_test_prediction.mean()
                self.__last_test_prediction_with_no_bl_mean = no_bl_mean_test_prediction
                self.test_error_with_no_bl_mean.append(
                    mean_squared_error(y_true=eval_set[1][1], y_pred=self.__last_test_prediction_with_no_bl_mean))

                # -----------------------------------------------------------------------------------------------------------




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

            # -----------------------------------------------------------------------------------------------------------+
            negative_gradient_no_mean = self.__neg_gradient(y=y, y_hat=self.last_train_prediction_with_no_mean)
            new_y_no_mean = pd.Series(negative_gradient_no_mean)
            new_base_learner_with_no_average.fit(restricted_df, new_y_no_mean)
            self.base_learners_with_no_mean.append(new_base_learner_with_no_average)
            new_base_learner_with_no_average_prediction = self.settings.learning_rate * new_base_learner_with_no_average.predict(
                X[columns_to_keep])
            self.last_train_prediction_with_no_mean += new_base_learner_with_no_average_prediction
            self.train_error_with_no_mean.append(
                mean_squared_error(y_true=y, y_pred=self.last_train_prediction_with_no_mean))

            negative_gradient_no_own_mean = self.__neg_gradient(y=y,
                                                                y_hat=self.__last_train_prediction_with_no_own_mean)
            new_base_learner_with_no_own_mean.fit(restricted_df, negative_gradient_no_own_mean)
            self.base_learners_list_with_no_own_mean.append(new_base_learner_with_no_own_mean)
            base_learner_with_no_own_mean_prediction = (pd.Series(new_base_learner_with_no_own_mean.predict(
                restricted_df)) - negative_gradient_no_own_mean.mean()) * self.settings.learning_rate + negative_gradient_no_own_mean.mean()
            self.__last_train_prediction_with_no_own_mean += base_learner_with_no_own_mean_prediction
            self.y_mean_with_no_own_mean_list.append(negative_gradient_no_own_mean.mean())
            self.train_error_with_no_own_mean.append(
                mean_squared_error(y_true=y, y_pred=self.__last_train_prediction_with_no_own_mean))

            negative_gradient_no_bl_mean = self.__neg_gradient(y=y, y_hat=self.__last_train_prediction_with_no_bl_mean)
            new_base_learner_with_no_bl_mean.fit(restricted_df, negative_gradient_no_bl_mean)
            new_base_learner_with_no_bl_prediction = pd.Series(new_base_learner_with_no_bl_mean.predict(restricted_df))
            self.base_learners_list_with_no_bl_mean.append(new_base_learner_with_no_bl_mean)
            base_learner_with_no_bl_mean_prediction = (
                                                              new_base_learner_with_no_bl_prediction - new_base_learner_with_no_bl_prediction.mean()) * self.settings.learning_rate + new_base_learner_with_no_bl_prediction.mean()
            self.__last_train_prediction_with_no_bl_mean += base_learner_with_no_bl_mean_prediction
            self.train_error_with_no_bl_mean.append(
                mean_squared_error(y_true=y, y_pred=self.__last_train_prediction_with_no_bl_mean))

            # -----------------------------------------------------------------------------------------------------------

            if eval_set is not None:
                # we assume eval_set[1][0] is the test dataset
                assert isinstance(eval_set[1][0], pd.DataFrame)
                base_learner_prediction = self.settings.learning_rate * new_base_learner.predict(
                    eval_set[1][0][columns_to_keep])
                self.__last_test_prediction += base_learner_prediction
                test_mse = mean_squared_error(y_true=eval_set[1][1], y_pred=self.__last_test_prediction)
                self.test_error.append(test_mse)

                # ------------------------------------------------------------------------------------------------------
                new_base_learner_with_no_average_prediction = self.settings.learning_rate * pd.Series(
                    new_base_learner_with_no_average.predict(eval_set[1][0][columns_to_keep]))
                self.__last_test_prediction_with_no_mean += new_base_learner_with_no_average_prediction
                self.test_error_with_no_mean.append(
                    mean_squared_error(y_true=eval_set[1][1], y_pred=self.__last_test_prediction_with_no_mean))

                base_learner_with_no_own_mean_prediction = (pd.Series(new_base_learner_with_no_own_mean.predict(
                    eval_set[1][0][
                        columns_to_keep])) - negative_gradient_no_own_mean.mean()) * self.settings.learning_rate + negative_gradient_no_own_mean.mean()
                self.__last_test_prediction_with_no_own_mean += base_learner_with_no_own_mean_prediction
                self.test_error_with_no_own_mean.append(
                    mean_squared_error(y_true=eval_set[1][1], y_pred=self.__last_test_prediction_with_no_own_mean))


                no_bl_mean_test_prediction = pd.Series(
                    new_base_learner_with_no_bl_mean.predict(eval_set[1][0][columns_to_keep]))
                no_bl_mean_test_prediction = (
                                                                      no_bl_mean_test_prediction - no_bl_mean_test_prediction.mean()) * self.settings.learning_rate + no_bl_mean_test_prediction.mean()
                self.__last_test_prediction_with_no_bl_mean += no_bl_mean_test_prediction
                self.test_error_with_no_bl_mean.append(
                    mean_squared_error(y_true=eval_set[1][1], y_pred=self.__last_test_prediction_with_no_bl_mean))
                # ------------------------------------------------------------------------------------------------------

        return self

    def predict(self, X, **kwargs):
        prediction = []
        for i, base_learner in enumerate(self.base_learners_list):
            chosen_columns = self.considered_columns[i]
            base_learner_prediction = self.settings.learning_rate * base_learner.predict(X[chosen_columns], **kwargs)
            prediction.append(base_learner_prediction)

        return sum(prediction)

    def base_learner_predict_using_his_average(self, X, **kwargs):
        prediction = []
        base_learner_prediction = self.settings.learning_rate * base_learner.predict(X[chosen_columns], **kwargs)

    def base_learner_predict_using_training_average(self, X, **kwargs):
        prediction = []
        base_learner_prediction = self.settings.learning_rate * base_learner.predict(X[chosen_columns], **kwargs)

    def base_learner_predict_using_just_learning_rate(self, X, **kwargs):
        prediction = []
        base_learner_prediction = self.settings.learning_rate * base_learner.predict(X[chosen_columns], **kwargs)

    def evaluate(self, X, y, **kwargs):
        prediction = self.predict(X, **kwargs)
        mse = mean_squared_error(y_true=y, y_pred=prediction)
        return mse

    def get_model(self):
        return self.base_learners_list

    @staticmethod
    def __neg_gradient(y, y_hat):
        return y - y_hat
