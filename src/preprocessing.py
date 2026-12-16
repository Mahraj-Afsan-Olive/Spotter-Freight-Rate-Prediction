
# Importing necessary libraries

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


# Defining the target variable

TARGET = "posted_rate"


# Defining the core feature set

CORE_FEATURES = [
    "pickup",
    "delivery",
    "distance",
    "equipment",
    "weight",
    "date",
    "weight_missing"
]


# Defining additional enriched features

ADDITIONAL_FEATURES = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "market_index",
    "market_index_missing"
]


# Combining core and additional features

ENRICHED_FEATURES = CORE_FEATURES + ADDITIONAL_FEATURES


# Defining features generated during preprocessing

GENERATED_FEATURES = [
    "weight_missing",
    "market_index_missing"
]


# Defining a reusable freight preprocessing class

class FreightPreprocessor(TransformerMixin, BaseEstimator):

    def __init__(self, feature_set="core"):

        self.feature_set = feature_set


    # Identifying the required feature configuration

    def _get_features(self):

        if self.feature_set == "core":

            return CORE_FEATURES.copy()

        elif self.feature_set == "enriched":

            return ENRICHED_FEATURES.copy()

        else:

            raise ValueError(
                "feature_set must be 'core' or 'enriched'."
            )


    # Checking required raw input columns

    def _validate_columns(self, X, features):

        required_columns = [
            column for column in features
            if column not in GENERATED_FEATURES
        ]

        missing_columns = [
            column for column in required_columns
            if column not in X.columns
        ]

        if missing_columns:

            raise ValueError(
                f"Missing required columns: {missing_columns}"
            )


    # Identifying missing and invalid numerical values

    @staticmethod
    def _invalid_mask(series):

        return (
            series.isna() |
            (series <= 0) |
            ~np.isfinite(series)
        )


    # Learning preprocessing statistics from training data

    def fit(self, X, y=None):

        features = self._get_features()

        self._validate_columns(X, features)

        training_data = X.copy()


        # Identifying invalid shipment weights

        invalid_weights = self._invalid_mask(
            training_data["weight"]
        )

        training_data.loc[
            invalid_weights, "weight"
        ] = np.nan


        # Learning equipment-specific weight medians

        self.equipment_weight_medians_ = (
            training_data.groupby("equipment")["weight"]
            .median()
        )


        # Learning the global training weight median

        self.global_weight_median_ = (
            training_data["weight"].median()
        )

        if not np.isfinite(self.global_weight_median_):

            raise ValueError(
                "No valid training weights available."
            )


        # Learning market index statistics for enriched features

        if self.feature_set == "enriched":

            invalid_market = self._invalid_mask(
                training_data["market_index"]
            )

            training_data.loc[
                invalid_market, "market_index"
            ] = np.nan

            self.market_index_median_ = (
                training_data["market_index"].median()
            )

            if not np.isfinite(self.market_index_median_):

                raise ValueError(
                    "No valid training market index values available."
                )


        # Storing the fitted feature configuration

        self.feature_columns_ = features
        self.fitted_feature_set_ = self.feature_set

        return self


    # Applying learned preprocessing statistics

    def transform(self, X):

        check_is_fitted(
            self,
            attributes=[
                "feature_columns_",
                "equipment_weight_medians_",
                "global_weight_median_",
                "fitted_feature_set_"
            ]
        )

        self._validate_columns(
            X,
            self.feature_columns_
        )

        processed_df = X.copy()


        # Converting shipment dates to datetime format

        processed_df["date"] = pd.to_datetime(
            processed_df["date"],
            format="%Y-%m-%d"
        )


        # Converting shipment weights to floating-point values

        processed_df["weight"] = (
            processed_df["weight"].astype(float)
        )


        # Identifying missing and invalid shipment weights

        invalid_weights = self._invalid_mask(
            processed_df["weight"]
        )


        # Creating the missing-weight indicator

        processed_df["weight_missing"] = (
            invalid_weights.astype("int8")
        )


        # Replacing invalid weights with missing values

        processed_df.loc[
            invalid_weights, "weight"
        ] = np.nan


        # Mapping equipment types to learned median weights

        median_weights = (
            processed_df["equipment"]
            .map(self.equipment_weight_medians_)
        )


        # Filling missing weights using equipment-specific medians

        processed_df["weight"] = (
            processed_df["weight"]
            .fillna(median_weights)
        )


        # Filling remaining missing weights using the global median

        processed_df["weight"] = (
            processed_df["weight"]
            .fillna(self.global_weight_median_)
        )


        # Handling market index values for enriched features

        if self.fitted_feature_set_ == "enriched":

            invalid_market = self._invalid_mask(
                processed_df["market_index"]
            )


            # Creating the missing market index indicator

            processed_df["market_index_missing"] = (
                invalid_market.astype("int8")
            )


            # Replacing invalid market index values

            processed_df.loc[
                invalid_market, "market_index"
            ] = np.nan


            # Filling missing market index values using the learned median

            processed_df["market_index"] = (
                processed_df["market_index"]
                .fillna(self.market_index_median_)
            )


        # Selecting the configured feature columns

        processed_df = processed_df[
            self.feature_columns_
        ].copy()


        # Checking processed features for unexpected missing values

        if processed_df.isna().any().any():

            missing_columns = processed_df.columns[
                processed_df.isna().any()
            ].tolist()

            raise ValueError(
                f"Unexpected missing values: {missing_columns}"
            )


        # Checking numerical features for infinite values

        numerical_features = processed_df.select_dtypes(
            include=np.number
        )

        if not np.isfinite(numerical_features).all().all():

            raise ValueError(
                "Unexpected infinite numerical values."
            )

        return processed_df


    # Returning the processed feature names

    def get_feature_names_out(self, input_features=None):

        check_is_fitted(
            self,
            attributes=["feature_columns_"]
        )

        return np.asarray(
            self.feature_columns_,
            dtype=object
        )
