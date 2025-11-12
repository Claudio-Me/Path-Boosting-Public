import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from classes import analysis
import os

from classes.extended_path_boosting.utils import data_saving
import matplotlib.pyplot as plt


def training_results(extended_pattern_boosting):
    x_df_test, y_test = extended_pattern_boosting.split_target_from_dataframe(
        extended_pattern_boosting.test_ebm_dataframe)
    x_df_train, y_train = extended_pattern_boosting.split_target_from_dataframe(
        extended_pattern_boosting.train_ebm_dataframe)
    parameters_xgb_stumps = {
        'n_estimators': extended_pattern_boosting.settings.n_estimators,
        'booster': 'gbtree',  # gbtree # gblinear
        'max_depth': 1,
        'learning_rate': extended_pattern_boosting.settings.learning_rate,
        'objective': 'reg:squarederror',
        'reg_lambda': 0,
        'alpha': 0,
        'random_state': 0,
    }

    # Initialize the XGBoost model with stumps (max_depth=1)
    xgb_stumps_model = xgb.XGBRegressor(**parameters_xgb_stumps)
    eval_set = [(extended_pattern_boosting.train_bm_df, y_train), (extended_pattern_boosting.test_bm_df, y_test)]
    # Train the model on the training boosting matrix
    xgb_stumps_model.fit(extended_pattern_boosting.train_bm_df, y_train, eval_set=eval_set)
    test_results = xgb_stumps_model.evals_result()['validation_1']['rmse']
    test_results_MSE = [x ** 2 for x in test_results]

    train_results = xgb_stumps_model.evals_result()['validation_0']['rmse']
    train_results_MSE = [x ** 2 for x in test_results]

    # --------------------------------------------------------------------------------------------------------------
    # debugging
    selected_features_by_xgb_stumps_model = [name for name, importance in
                                             zip(xgb_stumps_model.get_booster().feature_names,
                                                 xgb_stumps_model.feature_importances_) if importance > 0]

    feature_importances = xgb_stumps_model.feature_importances_
    feature_names = xgb_stumps_model.get_booster().feature_names

    # Create a list of tuples (feature_name, importance) and sort it by importance
    sorted_features = sorted(zip(feature_names, feature_importances), key=lambda x: x[1], reverse=True)

    # Extract the feature names in the order of their selection
    selected_features_order = [feature for feature, importance in sorted_features]
    # Check if all elements in self.paths_selected_by_epb are present in selected_features_order
    present = all(str(path) in selected_features_order for path in extended_pattern_boosting.paths_selected_by_epb)

    # Print the result
    print(f"All elements in self.paths_selected_by_epb that are present in selected_features_order: {present}")

    # --------------------------------------------------------------------------------------------------------------

    # Calculate the MSE for each iteration using staged_predict
    mse_test_stumps_list = []
    for i in range(1, xgb_stumps_model.n_estimators + 1):
        y_pred = xgb_stumps_model.predict(extended_pattern_boosting.test_bm_df, iteration_range=(0, i))
        mse = mean_squared_error(y_test, y_pred)
        mse_test_stumps_list.append(mse)

    mse_train_stumps_list = []
    for i in range(1, xgb_stumps_model.n_estimators + 1):
        y_pred = xgb_stumps_model.predict(extended_pattern_boosting.train_bm_df, iteration_range=(0, i))
        mse = mean_squared_error(y_train, y_pred)
        mse_train_stumps_list.append(mse)

    predictions = extended_pattern_boosting.model.predict(x_df_test)

    test_errors_lists = [extended_pattern_boosting.model.test_error, test_results_MSE,
                         extended_pattern_boosting.model.test_error_with_no_mean,
                         extended_pattern_boosting.model.test_error_with_no_own_mean,
                         extended_pattern_boosting.model.test_error_with_no_bl_mean]

    train_errors_lists = [extended_pattern_boosting.model.train_error, mse_train_stumps_list,
                          extended_pattern_boosting.model.train_error_with_no_mean,
                          extended_pattern_boosting.model.train_error_with_no_own_mean,
                          extended_pattern_boosting.model.train_error_with_no_bl_mean]

    labels_list = ["extended_path_boost", "xgb_stumps_model", "base learner with no initial mean",
                   "base learner with no own mean", "base learner with no bl mean"]

    test_errors_lists = [ test_results_MSE,
                         extended_pattern_boosting.model.test_error_with_no_mean,
                         extended_pattern_boosting.model.test_error_with_no_own_mean,
                         extended_pattern_boosting.model.test_error_with_no_bl_mean]

    train_errors_lists = [ mse_train_stumps_list,
                          extended_pattern_boosting.model.train_error_with_no_mean,
                          extended_pattern_boosting.model.train_error_with_no_own_mean,
                          extended_pattern_boosting.model.train_error_with_no_bl_mean]

    labels_list = [ "xgb_stumps_model", "base learner with no initial mean",
                   "base learner with no own mean", "base learner with no bl mean"]

    saving_folder = data_saving.get_folder_for_extended_path_boosting_results(extended_pattern_boosting.settings)
    fig, ax = analysis.plot_error_evolution(error_list=extended_pattern_boosting.model.test_error,
                                            dataset='test_extended_path_boost',
                                            show=True,
                                            save=True)
    fig.savefig(os.path.join(saving_folder, "test_extended_path_boost.png"))

    fig, ax = analysis.plot_error_evolution(error_list=extended_pattern_boosting.model.train_error,
                                            dataset='train_extended_path_boost',
                                            show=True,
                                            save=True)
    fig.savefig(os.path.join(saving_folder, "train_extended_path_boost.png"))

    fig, ax = analysis.plot_comparison_error_evolution(error_lists=test_errors_lists,
                                                       labels=labels_list,
                                                       dataset="test error comparison",
                                                       show=True)
    fig.savefig(os.path.join(saving_folder, "test_error_comparison.png"))

    fig, ax = analysis.plot_comparison_error_evolution(error_lists=train_errors_lists,
                                                       labels=labels_list,
                                                       dataset="train error comparison",
                                                       show=True)
    fig.savefig(os.path.join(saving_folder, "train_error_comparison.png"))

    mse = mean_squared_error(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_true=y_test, y_pred=predictions)

    print("Mean Squared Error:", mse)
    print("Mean Absolute Error:", mae)
    print("R-Squared:", r2)
    print(f"{extended_pattern_boosting.paths_selected_by_epb=}")

    # Plotting the feature importance
    # xgb.plot_importance(bst)
    # plt.show()

    fig, ax = analysis.density_scatterplot(y_test, predictions, show_fig=True)

    fig.savefig(os.path.join(saving_folder, "density_scatterplot.png"))

    # Optional: Return the metrics if you need them for further analysis
    return {
        'mean_squared_error': mse,
        'mean_absolute_error': mae,
        'r2_score': r2
    }
