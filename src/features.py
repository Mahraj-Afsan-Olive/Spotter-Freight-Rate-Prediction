
# Importing necessary libraries

import numpy as np
import pandas as pd

from sklearn.base import TransformerMixin, BaseEstimator
from sklearn.utils.validation import check_is_fitted


# Defining temporal feature names

TEMPORAL_FEATURES = [
    "day_of_week_sin",
    "day_of_week_cos"
]


# Defining a reusable temporal feature transformer

class TemporalFeatureEngineer(TransformerMixin, BaseEstimator):

    # Checking required input columns

    def fit(self, X, y=None):

        if "date" not in X.columns:

            raise ValueError(
                "The date column is required."
            )

        self.feature_names_in_ = np.asarray(
            X.columns,
            dtype=object
        )

        return self


    # Generating temporal features

    def transform(self, X):

        check_is_fitted(
            self,
            attributes=["feature_names_in_"]
        )

        transformed_df = X.copy()


        # Converting shipment dates to datetime format

        dates = pd.to_datetime(
            transformed_df["date"],
            format="%Y-%m-%d"
        )


        # Checking for invalid or missing dates

        if dates.isna().any():

            raise ValueError(
                "Missing shipment dates detected."
            )


        # Extracting numerical weekdays

        day_of_week = dates.dt.dayofweek


        # Calculating weekly cyclical angles

        weekly_angle = (
            2 * np.pi * day_of_week / 7
        )


        # Generating cyclical weekday features

        transformed_df["day_of_week_sin"] = (
            np.sin(weekly_angle)
        )

        transformed_df["day_of_week_cos"] = (
            np.cos(weekly_angle)
        )

        return transformed_df


    # Returning generated feature names

    def get_feature_names_out(self, input_features=None):

        check_is_fitted(
            self,
            attributes=["feature_names_in_"]
        )

        return np.concatenate([
            self.feature_names_in_,
            np.asarray(TEMPORAL_FEATURES, dtype=object)
        ])

# Defining nonlinear distance feature names

NONLINEAR_DISTANCE_FEATURES = [
    "log_distance",
    "distance_above_500",
    "distance_above_1000",
    "distance_above_2000"
]


# Defining equipment-distance interaction feature names

EQUIPMENT_INTERACTION_FEATURES = [
    "distance_x_reefer",
    "distance_x_flatbed"
]


# Defining a reusable distance feature transformer

class DistanceFeatureEngineer(TransformerMixin, BaseEstimator):

    def __init__(
        self,
        use_nonlinear=True,
        use_interactions=True
    ):

        self.use_nonlinear = use_nonlinear
        self.use_interactions = use_interactions


    # Checking required input columns

    def fit(self, X, y=None):

        required_columns = ["distance"]

        if self.use_interactions:
            required_columns.append("equipment")

        missing_columns = [
            column for column in required_columns
            if column not in X.columns
        ]

        if missing_columns:

            raise ValueError(
                f"Missing required columns: {missing_columns}"
            )

        self.feature_names_in_ = np.asarray(
            X.columns,
            dtype=object
        )

        return self


    # Generating nonlinear and interaction features

    def transform(self, X):

        check_is_fitted(
            self,
            attributes=["feature_names_in_"]
        )

        transformed_df = X.copy()

        distance = transformed_df["distance"].astype(float)


        # Checking shipment distance validity

        if (
            not np.isfinite(distance).all()
            or (distance <= 0).any()
        ):

            raise ValueError(
                "Shipment distances must be finite and positive."
            )


        # Generating nonlinear distance features

        if self.use_nonlinear:

            transformed_df["log_distance"] = (
                np.log1p(distance)
            )

            for threshold in [500, 1000, 2000]:

                transformed_df[
                    f"distance_above_{threshold}"
                ] = np.maximum(
                    distance - threshold,
                    0
                )


        # Generating equipment-distance interaction features

        if self.use_interactions:

            transformed_df["distance_x_reefer"] = (
                distance *
                transformed_df["equipment"].eq("Reefer")
            )

            transformed_df["distance_x_flatbed"] = (
                distance *
                transformed_df["equipment"].eq("Flatbed")
            )

        return transformed_df


    # Returning generated feature names

    def get_feature_names_out(self, input_features=None):

        check_is_fitted(
            self,
            attributes=["feature_names_in_"]
        )

        generated_features = []

        if self.use_nonlinear:

            generated_features += NONLINEAR_DISTANCE_FEATURES

        if self.use_interactions:

            generated_features += EQUIPMENT_INTERACTION_FEATURES

        return np.concatenate([
            self.feature_names_in_,
            np.asarray(generated_features, dtype=object)
        ])
