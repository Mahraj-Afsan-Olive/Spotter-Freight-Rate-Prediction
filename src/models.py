
# Importing necessary libraries

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.utils.validation import check_is_fitted
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import HuberRegressor
from copy import deepcopy
from catboost import CatBoostRegressor

from src.preprocessing import FreightPreprocessor

from src.features import (
    TemporalFeatureEngineer,
    DistanceFeatureEngineer,
    TEMPORAL_FEATURES,
    NONLINEAR_DISTANCE_FEATURES,
    EQUIPMENT_INTERACTION_FEATURES
)


# Defining the selected numerical features

CORE_NUMERICAL_FEATURES = (
    ["distance", "weight"] +
    TEMPORAL_FEATURES +
    NONLINEAR_DISTANCE_FEATURES +
    EQUIPMENT_INTERACTION_FEATURES
)


# Defining categorical and binary features

CORE_CATEGORICAL_FEATURES = [
    "pickup",
    "delivery",
    "equipment"
]

CORE_BINARY_FEATURES = [
    "weight_missing"
]


# Building the selected core Huber pipeline

def build_core_huber_pipeline():

    column_transformer = ColumnTransformer(
        transformers=[
            (
                "numerical",
                StandardScaler(),
                CORE_NUMERICAL_FEATURES
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CORE_CATEGORICAL_FEATURES
            ),
            (
                "binary",
                "passthrough",
                CORE_BINARY_FEATURES
            )
        ],
        remainder="drop"
    )

    return Pipeline([
        (
            "preprocessing",
            FreightPreprocessor(feature_set="core")
        ),
        (
            "temporal_features",
            TemporalFeatureEngineer()
        ),
        (
            "distance_features",
            DistanceFeatureEngineer(
                use_nonlinear=True,
                use_interactions=True
            )
        ),
        (
            "feature_transformation",
            column_transformer
        ),
        (
            "regression",
            HuberRegressor(
                epsilon=1.35,
                alpha=0.0001,
                max_iter=1000,
                tol=1e-5
            )
        )
    ])


# Defining a reusable freight rate regression wrapper

class FreightRateRegressor(RegressorMixin, BaseEstimator):

    def __init__(
        self,
        estimator,
        target_mode="weighted_rpm"
    ):

        self.estimator = estimator
        self.target_mode = target_mode


    # Extracting and validating original shipment distances

    @staticmethod
    def _get_distance(X):

        distance = X["distance"].to_numpy(dtype=float)

        if (
            not np.isfinite(distance).all()
            or (distance <= 0).any()
        ):

            raise ValueError(
                "Shipment distances must be finite and positive."
            )

        return distance


    # Training the regression model

    def fit(self, X, y):

        valid_modes = [
            "direct",
            "rpm",
            "weighted_rpm"
        ]

        if self.target_mode not in valid_modes:

            raise ValueError(
                f"Invalid target mode: {self.target_mode}"
            )


        # Checking feature and target alignment

        if isinstance(y, pd.Series):

            if not X.index.equals(y.index):

                raise ValueError(
                    "Feature and target indices do not match."
                )


        # Validating training target values

        y = np.asarray(y, dtype=float)

        if (
            y.ndim != 1
            or len(y) != len(X)
            or not np.isfinite(y).all()
            or (y <= 0).any()
        ):

            raise ValueError(
                "Invalid training target values."
            )


        # Creating an independent regression pipeline

        self.estimator_ = clone(self.estimator)

        self.target_mode_ = self.target_mode


        # Preparing the training target

        distance = self._get_distance(X)

        if self.target_mode_ == "direct":

            target = y

        else:

            target = y / distance


        # Training with distance-based sample weights

        if self.target_mode_ == "weighted_rpm":

            sample_weights = (
                distance / distance.mean()
            )

            self.estimator_.fit(
                X,
                target,
                regression__sample_weight=sample_weights
            )

        else:

            self.estimator_.fit(
                X,
                target
            )

        return self


    # Generating total freight rate predictions

    def predict(self, X):

        check_is_fitted(
            self,
            attributes=[
                "estimator_",
                "target_mode_"
            ]
        )


        # Generating underlying regression predictions

        predictions = np.asarray(
            self.estimator_.predict(X),
            dtype=float
        )


        # Reconstructing freight rates from RPM predictions

        if self.target_mode_ in ["rpm", "weighted_rpm"]:

            distance = self._get_distance(X)

            predictions = predictions * distance


        # Checking prediction validity

        if (
            predictions.ndim != 1
            or len(predictions) != len(X)
            or not np.isfinite(predictions).all()
        ):

            raise ValueError(
                "Invalid freight rate predictions."
            )

        return predictions


# Building a reusable CatBoost regression pipeline


# Defining a clone-compatible CatBoost regression class

class CloneableCatBoostRegressor(CatBoostRegressor):

    # Creating an independent unfitted CatBoost estimator

    def __sklearn_clone__(self):

        parameters = deepcopy(
            self.get_params(deep=False)
        )

        return type(self)(**parameters)


# Building a reusable CatBoost regression pipeline

def build_core_catboost_pipeline(
    iterations=600,
    depth=6,
    learning_rate=0.08,
    loss_function="MAE"
):

    # Selecting numerical, categorical and binary features

    selected_features = (
        CORE_NUMERICAL_FEATURES +
        CORE_CATEGORICAL_FEATURES +
        CORE_BINARY_FEATURES
    )


    # Preserving named features and categorical values

    column_transformer = ColumnTransformer(
        transformers=[
            (
                "selected",
                "passthrough",
                selected_features
            )
        ],
        remainder="drop",
        verbose_feature_names_out=False
    ).set_output(transform="pandas")


    # Initializing the clone-compatible CatBoost regression model

    catboost_model = CloneableCatBoostRegressor(
        iterations=iterations,
        depth=depth,
        learning_rate=learning_rate,
        loss_function=loss_function,
        cat_features=CORE_CATEGORICAL_FEATURES.copy(),
        random_seed=42,
        thread_count=6,
        task_type="CPU",
        verbose=False,
        allow_writing_files=False
    )


    # Building the complete regression pipeline

    return Pipeline([
        (
            "preprocessing",
            FreightPreprocessor(feature_set="core")
        ),
        (
            "temporal_features",
            TemporalFeatureEngineer()
        ),
        (
            "distance_features",
            DistanceFeatureEngineer(
                use_nonlinear=True,
                use_interactions=True
            )
        ),
        (
            "feature_transformation",
            column_transformer
        ),
        (
            "regression",
            catboost_model
        )
    ])

# Building a reusable XGBoost regression pipeline

def build_core_xgboost_pipeline(
    n_estimators=600,
    max_depth=6,
    learning_rate=0.08,
    objective="reg:absoluteerror"
):

    # Importing the XGBoost regression algorithm

    from xgboost import XGBRegressor


    # Reusing the selected core feature pipeline

    pipeline = build_core_huber_pipeline()


    # Initializing the XGBoost regression model

    xgboost_model = XGBRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        objective=objective,
        eval_metric="mae",
        subsample=0.9,
        colsample_bytree=0.9,
        reg_alpha=0.0,
        reg_lambda=1.0,
        min_child_weight=5,
        tree_method="hist",
        device="cpu",
        random_state=42,
        n_jobs=6,
        verbosity=0
    )


    # Configuring dense one-hot encoding and replacing the regressor

    pipeline.set_params(
        feature_transformation__categorical__sparse_output=False,
        regression=xgboost_model
    )

    return pipeline

# Building a geographical Huber regression pipeline

def build_geographical_huber_pipeline():

    # Defining geographical coordinate features

    geographical_features = [
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon"
    ]


    # Extending the selected numerical features

    numerical_features = (
        CORE_NUMERICAL_FEATURES +
        geographical_features
    )


    # Creating geographical feature transformations

    column_transformer = ColumnTransformer(
        transformers=[
            (
                "numerical",
                StandardScaler(),
                numerical_features
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CORE_CATEGORICAL_FEATURES
            ),
            (
                "binary",
                "passthrough",
                CORE_BINARY_FEATURES
            )
        ],
        remainder="drop"
    )


    # Reusing the selected Huber regression pipeline

    pipeline = build_core_huber_pipeline()


    # Enabling geographical inputs without selecting market index

    pipeline.set_params(
        preprocessing__feature_set="enriched",
        feature_transformation=column_transformer
    )

    return pipeline
