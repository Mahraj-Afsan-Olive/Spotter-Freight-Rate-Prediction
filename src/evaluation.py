
# Importing necessary libraries

import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
    median_absolute_error
)


# Defining a reusable regression evaluation function

def evaluate_regression(y_true, y_pred):

    # Checking index alignment for pandas Series

    if isinstance(y_true, pd.Series) and isinstance(y_pred, pd.Series):

        if not y_true.index.equals(y_pred.index):

            raise ValueError(
                "Actual and predicted value indices do not match."
            )


    # Converting actual and predicted values to numerical arrays

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)


    # Checking input dimensions

    if y_true.ndim != 1 or y_pred.ndim != 1:

        raise ValueError(
            "Actual and predicted values must be one-dimensional."
        )


    # Checking the number of observations

    if len(y_true) != len(y_pred):

        raise ValueError(
            "Actual and predicted values must have equal lengths."
        )

    if len(y_true) < 2:

        raise ValueError(
            "At least two observations are required."
        )


    # Checking values for missing or infinite observations

    if not np.isfinite(y_true).all():

        raise ValueError(
            "Actual values contain missing or infinite observations."
        )

    if not np.isfinite(y_pred).all():

        raise ValueError(
            "Predicted values contain missing or infinite observations."
        )


    # Calculating regression evaluation metrics

    mae = mean_absolute_error(y_true, y_pred)

    rmse = root_mean_squared_error(y_true, y_pred)

    r2 = r2_score(y_true, y_pred)

    medae = median_absolute_error(y_true, y_pred)


    # Calculating weighted absolute percentage error

    denominator = np.abs(y_true).sum()

    wape = (
        np.abs(y_true - y_pred).sum() /
        denominator * 100
        if denominator > 0
        else np.nan
    )


    # Returning the calculated evaluation metrics

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2),
        "MedAE": float(medae),
        "WAPE": float(wape)
    }


# Defining a reusable model comparison function

def compare_models(results, sort_by="MAE"):

    # Converting model evaluation results into a DataFrame

    comparison_df = pd.DataFrame.from_dict(
        results,
        orient="index"
    )

    comparison_df.index.name = "Model"


    # Checking the selected sorting metric

    if sort_by not in comparison_df.columns:

        raise ValueError(
            f"Unknown evaluation metric: {sort_by}"
        )


    # Sorting models according to evaluation performance

    comparison_df = comparison_df.sort_values(
        by=sort_by,
        ascending=(sort_by != "R2")
    )

    return comparison_df
