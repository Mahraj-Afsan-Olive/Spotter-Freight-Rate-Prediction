
# Importing necessary libraries

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from src.models import (
    FreightRateRegressor,
    build_core_huber_pipeline,
    build_core_xgboost_pipeline,
    build_geographical_huber_pipeline
)


# Defining the city-aware freight rate ensemble

class CityAwareFreightEnsemble(RegressorMixin, BaseEstimator):

    # Validating shipment location inputs

    @staticmethod
    def _validate_locations(X):

        if not isinstance(X, pd.DataFrame):

            raise TypeError(
                "Shipment inputs must be a pandas DataFrame."
            )

        required_columns = [
            "pickup",
            "delivery"
        ]

        missing_columns = [
            column
            for column in required_columns
            if column not in X.columns
        ]

        if missing_columns:

            raise ValueError(
                f"Missing location columns: {missing_columns}"
            )

        if X[required_columns].isna().any().any():

            raise ValueError(
                "Shipment locations cannot contain missing values."
            )

        if X.empty:

            raise ValueError(
                "Shipment inputs cannot be empty."
            )


    # Training all selected component models

    def fit(self, X, y):

        self._validate_locations(X)


        # Recording historical city availability

        known_pickup_cities = set(
            X["pickup"]
        )

        known_delivery_cities = set(
            X["delivery"]
        )


        # Initializing the core Huber regression model

        core_huber = FreightRateRegressor(
            estimator=build_core_huber_pipeline(),
            target_mode="weighted_rpm"
        )


        # Initializing the XGBoost regression model

        xgboost = FreightRateRegressor(
            estimator=build_core_xgboost_pipeline(),
            target_mode="weighted_rpm"
        )


        # Initializing the geographical Huber model

        geographical_huber = FreightRateRegressor(
            estimator=build_geographical_huber_pipeline(),
            target_mode="weighted_rpm"
        )


        # Training the selected regression models

        core_huber.fit(X, y)

        xgboost.fit(X, y)

        geographical_huber.fit(X, y)


        # Storing fitted models and historical city information

        self.core_huber_ = core_huber

        self.xgboost_ = xgboost

        self.geographical_huber_ = geographical_huber

        self.known_pickup_cities_ = known_pickup_cities

        self.known_delivery_cities_ = known_delivery_cities

        return self


    # Identifying shipments involving unfamiliar cities

    def get_unseen_city_mask(self, X):

        check_is_fitted(
            self,
            attributes=[
                "known_pickup_cities_",
                "known_delivery_cities_"
            ]
        )

        self._validate_locations(X)


        # Identifying unfamiliar pickup cities

        unseen_pickup = (
            ~X["pickup"].isin(
                self.known_pickup_cities_
            )
        )


        # Identifying unfamiliar delivery cities

        unseen_delivery = (
            ~X["delivery"].isin(
                self.known_delivery_cities_
            )
        )


        # Combining location novelty conditions

        return (
            unseen_pickup | unseen_delivery
        ).rename("unseen_city")


    # Generating city-aware freight rate predictions

    def predict(self, X):

        check_is_fitted(
            self,
            attributes=[
                "core_huber_",
                "xgboost_",
                "geographical_huber_"
            ]
        )


        # Identifying known-city and unseen-city shipments

        unseen_mask = (
            self.get_unseen_city_mask(X)
            .to_numpy(dtype=bool)
        )

        known_mask = ~unseen_mask


        # Generating shared XGBoost predictions

        xgboost_predictions = (
            self.xgboost_.predict(X)
        )


        # Initializing final freight rate predictions

        final_predictions = np.full(
            len(X),
            np.nan,
            dtype=float
        )


        # Generating known-city ensemble predictions

        if known_mask.any():

            known_inputs = X.iloc[
                np.flatnonzero(known_mask)
            ]

            huber_predictions = (
                self.core_huber_.predict(
                    known_inputs
                )
            )

            final_predictions[known_mask] = (

                0.5 * huber_predictions +

                0.5 * xgboost_predictions[known_mask]

            )


        # Generating unseen-city ensemble predictions

        if unseen_mask.any():

            unseen_inputs = X.iloc[
                np.flatnonzero(unseen_mask)
            ]

            geographical_predictions = (
                self.geographical_huber_.predict(
                    unseen_inputs
                )
            )

            final_predictions[unseen_mask] = (

                0.5 * geographical_predictions +

                0.5 * xgboost_predictions[unseen_mask]

            )


        # Checking final prediction integrity

        if (
            len(final_predictions) != len(X)
            or not np.isfinite(final_predictions).all()
            or (final_predictions <= 0).any()
        ):

            raise ValueError(
                "Invalid final freight rate predictions."
            )

        return final_predictions
