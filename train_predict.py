
# Importing necessary libraries

import numpy as np
import pandas as pd

from pathlib import Path
from time import perf_counter

from src.ensemble import CityAwareFreightEnsemble


# Defining project directory paths

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"

OUTPUT_DIR = PROJECT_ROOT / "scorer_results"


# Defining input file paths

TRAIN_PATH = DATA_DIR / "train_test.csv"

VALIDATION_PATH = DATA_DIR / "validation.csv"

TEMPLATE_PATH = DATA_DIR / "validation_predictions_template.csv"

DECEMBER_PATH = DATA_DIR / "december_chart_inputs.csv"


# Defining output file paths

VALIDATION_OUTPUT_PATH = (
    PROJECT_ROOT / "validation_predictions.csv"
)

DECEMBER_OUTPUT_PATH = (
    OUTPUT_DIR / "december_chart_inputs.csv"
)


# Defining expected dataset dimensions

EXPECTED_TRAIN_ROWS = 48000

EXPECTED_VALIDATION_ROWS = 12000

EXPECTED_DECEMBER_ROWS = 31


# Defining excluded predictor columns

EXCLUDED_FEATURES = [
    "load_id",
    "posted_rate",
    "quote_signal",
    "predicted_rate"
]


# Defining expected output column structures

VALIDATION_COLUMNS = [
    "load_id",
    "predicted_rate"
]

DECEMBER_COLUMNS = [
    "pickup",
    "delivery",
    "distance",
    "equipment",
    "weight",
    "date",
    "predicted_rate"
]


# Defining expected official validation identifiers

EXPECTED_VALIDATION_IDS = {
    f"TE-{index:06d}"
    for index in range(
        1,
        EXPECTED_VALIDATION_ROWS + 1
    )
}


# Loading and checking input datasets

def load_dataset(path, expected_rows):

    if not path.is_file():

        raise FileNotFoundError(
            f"Input file not found: {path}"
        )

    dataframe = pd.read_csv(path)

    if len(dataframe) != expected_rows:

        raise ValueError(
            f"{path.name}: expected {expected_rows} rows, "
            f"found {len(dataframe)}."
        )

    return dataframe


# Validating shipment identifiers

def validate_load_ids(dataframe):

    if "load_id" not in dataframe.columns:

        raise ValueError(
            "Missing load_id column."
        )

    if (
        dataframe["load_id"].isna().any()
        or dataframe["load_id"].duplicated().any()
    ):

        raise ValueError(
            "Missing or duplicate shipment identifiers."
        )


# Validating freight rate predictions

def validate_prediction_values(
    predictions,
    expected_rows
):

    predictions = np.asarray(
        predictions,
        dtype=float
    )

    if (
        predictions.ndim != 1
        or len(predictions) != expected_rows
        or not np.isfinite(predictions).all()
        or (predictions <= 0).any()
    ):

        raise ValueError(
            "Invalid freight rate predictions."
        )


# Preparing model input features

def prepare_features(dataframe):

    return dataframe.drop(
        columns=EXCLUDED_FEATURES,
        errors="ignore"
    ).copy()


# Loading and preparing the complete training dataset

def prepare_training_data():

    train_df = load_dataset(
        TRAIN_PATH,
        EXPECTED_TRAIN_ROWS
    )

    validate_load_ids(train_df)


    # Converting and sorting historical shipment dates

    train_df["date"] = pd.to_datetime(
        train_df["date"],
        format="%Y-%m-%d",
        errors="raise"
    )

    train_df = train_df.sort_values(
        "date"
    ).reset_index(drop=True)


    # Separating training features and targets

    X_train = prepare_features(train_df)

    y_train = pd.to_numeric(
        train_df["posted_rate"],
        errors="raise"
    ).astype(float)


    # Checking training target integrity

    validate_prediction_values(
        y_train,
        EXPECTED_TRAIN_ROWS
    )

    if not X_train.index.equals(y_train.index):

        raise ValueError(
            "Training feature and target indices do not match."
        )


    # Displaying training dataset information

    print("Training records:", len(X_train))

    print("Raw predictor columns:", X_train.shape[1])

    print(
        "Training date range:",
        X_train["date"].min().date(),
        "to",
        X_train["date"].max().date()
    )

    return X_train, y_train


# Training the final city-aware ensemble

def train_final_model(X_train, y_train):

    model = CityAwareFreightEnsemble()

    training_start = perf_counter()

    model.fit(
        X_train,
        y_train
    )

    training_duration = (
        perf_counter() - training_start
    )

    print("\nFinal ensemble trained successfully.")

    print(
        f"Training duration: "
        f"{training_duration:.4f} seconds"
    )

    print(
        "Known pickup cities:",
        len(model.known_pickup_cities_)
    )

    print(
        "Known delivery cities:",
        len(model.known_delivery_cities_)
    )

    return model


# Generating official validation predictions

def generate_validation_predictions(model):

    validation_df = load_dataset(
        VALIDATION_PATH,
        EXPECTED_VALIDATION_ROWS
    )

    template_df = load_dataset(
        TEMPLATE_PATH,
        EXPECTED_VALIDATION_ROWS
    )


    # Checking validation identifiers and template structure

    validate_load_ids(validation_df)

    validate_load_ids(template_df)

    if list(template_df.columns) != VALIDATION_COLUMNS:

        raise ValueError(
            "Invalid validation template column structure."
        )

    if (
        set(validation_df["load_id"]) != EXPECTED_VALIDATION_IDS
        or set(template_df["load_id"]) != EXPECTED_VALIDATION_IDS
    ):

        raise ValueError(
            "Validation identifiers do not match expected IDs."
        )


    # Preparing official validation features

    X_validation = prepare_features(
        validation_df
    )


    # Identifying known-city and unseen-city shipments

    unseen_city_mask = (
        model.get_unseen_city_mask(
            X_validation
        )
    )


    # Generating total freight rate predictions

    predictions = model.predict(
        X_validation
    )

    validate_prediction_values(
        predictions,
        EXPECTED_VALIDATION_ROWS
    )


    # Matching predictions to their shipment identifiers

    prediction_lookup = pd.Series(
        predictions,
        index=validation_df["load_id"],
        name="predicted_rate"
    )


    # Filling the official prediction template

    submission_df = template_df.copy()

    submission_df["predicted_rate"] = (
        submission_df["load_id"].map(
            prediction_lookup
        )
    )


    # Checking final submission integrity

    validate_prediction_values(
        submission_df["predicted_rate"],
        EXPECTED_VALIDATION_ROWS
    )

    if not submission_df["load_id"].equals(
        template_df["load_id"]
    ):

        raise ValueError(
            "Submission identifier order has changed."
        )


    # Displaying official validation prediction statistics

    print("\nOfficial validation predictions generated.")

    print("Prediction count:", len(submission_df))

    print(
        "Known-city shipments:",
        (~unseen_city_mask).sum()
    )

    print(
        "Unseen-city shipments:",
        unseen_city_mask.sum()
    )

    print(
        f"Minimum prediction: "
        f"${predictions.min():,.2f}"
    )

    print(
        f"Maximum prediction: "
        f"${predictions.max():,.2f}"
    )

    print(
        f"Mean prediction: "
        f"${predictions.mean():,.2f}"
    )

    return submission_df


# Generating fixed December freight rate predictions

def generate_december_predictions(model):

    december_df = load_dataset(
        DECEMBER_PATH,
        EXPECTED_DECEMBER_ROWS
    )


    # Checking the original December column structure

    if list(december_df.columns) != DECEMBER_COLUMNS:

        raise ValueError(
            "Invalid December input column structure."
        )


    # Checking the fixed December shipment dates

    dates = pd.to_datetime(
        december_df["date"],
        format="%Y-%m-%d",
        errors="raise"
    )

    expected_dates = pd.date_range(
        "2025-12-01",
        "2025-12-31",
        freq="D"
    )

    if (
        dates.duplicated().any()
        or set(dates) != set(expected_dates)
    ):

        raise ValueError(
            "Invalid December prediction dates."
        )


    # Checking the fixed December shipment characteristics

    fixed_inputs_valid = (

        december_df["pickup"].eq("Lexington").all()

        and december_df["delivery"].eq("Fort Wayne").all()

        and december_df["equipment"].eq("Dry Van").all()

        and np.isclose(
            december_df["distance"],
            360.0
        ).all()

        and np.isclose(
            december_df["weight"],
            32000.0
        ).all()

    )

    if not fixed_inputs_valid:

        raise ValueError(
            "December shipment characteristics have changed."
        )


    # Preparing December prediction features

    X_december = prepare_features(
        december_df
    )


    # Checking December city availability

    december_unseen_mask = (
        model.get_unseen_city_mask(
            X_december
        )
    )

    if december_unseen_mask.any():

        raise ValueError(
            "December inputs contain an unfamiliar city."
        )


    # Generating December freight rate predictions

    predictions = model.predict(
        X_december
    )

    validate_prediction_values(
        predictions,
        EXPECTED_DECEMBER_ROWS
    )


    # Filling the original December prediction column

    completed_december_df = december_df.copy()

    completed_december_df["predicted_rate"] = (
        predictions
    )


    # Displaying December prediction statistics

    print("\nDecember predictions generated.")

    print(
        "Prediction count:",
        len(completed_december_df)
    )

    print(
        "Unique predicted prices:",
        np.unique(
            predictions.round(6)
        ).size
    )

    print(
        f"Minimum prediction: "
        f"${predictions.min():,.2f}"
    )

    print(
        f"Maximum prediction: "
        f"${predictions.max():,.2f}"
    )

    print(
        f"Mean prediction: "
        f"${predictions.mean():,.2f}"
    )

    return completed_december_df


# Executing the complete training and inference workflow

def main():

    execution_start = perf_counter()

    print("=" * 60)

    print("Freight Rate Prediction")

    print("City-Aware Weighted RPM Ensemble")

    print("=" * 60)


    # Preparing the complete historical training dataset

    print("\n[1/4] Preparing training data")

    X_train, y_train = prepare_training_data()


    # Training the final ensemble

    print("\n[2/4] Training final ensemble")

    model = train_final_model(
        X_train,
        y_train
    )


    # Generating official validation predictions

    print("\n[3/4] Generating validation predictions")

    validation_predictions = (
        generate_validation_predictions(model)
    )


    # Generating fixed December predictions

    print("\n[4/4] Generating December predictions")

    december_predictions = (
        generate_december_predictions(model)
    )


    # Creating the generated output directory

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


    # Saving completed prediction files

    validation_predictions.to_csv(
        VALIDATION_OUTPUT_PATH,
        index=False
    )

    december_predictions.to_csv(
        DECEMBER_OUTPUT_PATH,
        index=False
    )


    # Displaying generated output paths

    print("\n" + "=" * 60)

    print("Prediction files saved successfully.")

    print(
        "Validation predictions:",
        VALIDATION_OUTPUT_PATH
    )

    print(
        "December predictions:",
        DECEMBER_OUTPUT_PATH
    )


    # Displaying total execution duration

    execution_duration = (
        perf_counter() - execution_start
    )

    print(
        f"Total execution time: "
        f"{execution_duration:.4f} seconds"
    )

    print("=" * 60)


# Running the standalone training and inference script

if __name__ == "__main__":

    main()
