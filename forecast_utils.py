import pandas as pd
import numpy as np
import patsy 
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import TimeSeriesSplit

PRICE_INCREASE_START_DATE = pd.Timestamp("2026-04-01")
PRICE_INCREASE_RATE = 0.03


def prepare_model_data(sales):

    df = sales.copy()

    # ---------------------------------------
    # 1. CALENDAR VARIABLES
    # ---------------------------------------

    df["date"] = pd.to_datetime(df["date"])

    df["month"] = df["date"].dt.month

    df["day_of_week"] = df["date"].dt.day_name()

    # ---------------------------------------
    # 2. LINEAR TIME TREND
    # ---------------------------------------

    reference_date = pd.Timestamp("2022-01-01")

    df["time_trend"] = (
        df["date"] - reference_date
    ).dt.days

    # ---------------------------------------
    # 3. CATEGORICAL PREDICTORS
    # ---------------------------------------

    df["holiday"] = df["holiday"].fillna("None")

    df["event"] = df["event"].fillna("None")

    # ---------------------------------------
    # 4. RETAIN OPEN DAYS
    # ---------------------------------------

    df = df[df["open"] == 1].copy()

    # ---------------------------------------
    # 5. SORT OBSERVATIONS
    # ---------------------------------------

    df = df.sort_values(
        ["store_id", "date"]
    ).reset_index(drop=True)

    return df

def split_model_data(df):

    # Training: 2022 through 2024
    training = df[
        df["date"] < "2025-01-01"
    ].copy()

    # Validation: 2025
    validation = df[
        (df["date"] >= "2025-01-01") &
        (df["date"] <= "2025-12-31")
    ].copy()

    return training, validation

# ---------------------------------------
# REGRESSION SPECIFICATION
# ---------------------------------------

# ---------------------------------------
# MODEL A: OLS WITH ALL PREDICTORS
# ---------------------------------------

MODEL_FORMULA = """
total_sales ~
    C(day_of_week) +
    C(month) +
    C(holiday) +
    C(event) +
    C(brock_session) +
    promo +
    temp_high_c +
    precip_mm +
    time_trend 
    
"""

CATEGORICAL_VARIABLES = [
    "day_of_week",
    "month",
    "holiday",
    "event",
    "brock_session"
]

# ---------------------------------------
# MODEL B: OLS WITHOUT TIME TREND
# ---------------------------------------

MODEL_B_FORMULA = """
total_sales ~
    C(day_of_week) +
    C(month) +
    C(holiday) +
    C(event) +
    C(brock_session) +
    promo +
    temp_high_c +
    precip_mm
"""

# ---------------------------------------
# STORE-SPECIFIC LASSO FORMULAS
# ---------------------------------------

STORE_FORMULAS = {
    "S01": MODEL_B_FORMULA,  # Without time trend
    "S02": MODEL_FORMULA,
    "S03": MODEL_FORMULA,
    "S04": MODEL_FORMULA,
    "S05": MODEL_FORMULA
}


# ---------------------------------------
# PREPARE CATEGORICAL LEVELS
# ---------------------------------------

def prepare_categories(training, validation):

    training = training.copy()
    validation = validation.copy()

    for variable in CATEGORICAL_VARIABLES:

        # ---------------------------------------
        # IDENTIFY TRAINING CATEGORIES
        # ---------------------------------------

        levels = sorted(
            training[variable].dropna().unique()
        )

        # ---------------------------------------
        # HANDLE UNSEEN MONTHS
        # ---------------------------------------

        if variable == "month":

            available_months = sorted(
                int(month) for month in levels
            )

            if not available_months:
                raise ValueError(
                    "No observed training months."
                )

            # Map unseen months to the nearest
            # month represented in training
            def nearest_month(month):

                if month in available_months:
                    return month

                return min(
                    available_months,
                    key=lambda m: (
                        abs(m - month),
                        m
                    )
                )

            validation[variable] = (
                validation[variable]
                .apply(nearest_month)
            )

        # ---------------------------------------
        # HANDLE UNSEEN HOLIDAYS AND EVENTS
        # ---------------------------------------

        elif variable in ["holiday", "event"]:

            # No holiday/event must be an observed
            # reference category in training.
            if "None" not in levels:

                raise ValueError(
                    f"No 'None' reference category "
                    f"observed for {variable}."
                )

            validation.loc[
                ~validation[variable].isin(levels),
                variable
            ] = "None"

        # ---------------------------------------
        # OTHER CATEGORICAL VARIABLES
        # ---------------------------------------

        else:

            remaining_unseen = (
                set(validation[variable].dropna().unique())
                - set(levels)
            )

            if remaining_unseen:

                raise ValueError(
                    f"Unseen categories in {variable}: "
                    f"{remaining_unseen}"
                )

        # ---------------------------------------
        # APPLY CONSISTENT CATEGORIES
        # ---------------------------------------

        training[variable] = pd.Categorical(
            training[variable],
            categories=levels
        )

        validation[variable] = pd.Categorical(
            validation[variable],
            categories=levels
        )

        # Verify no categories were lost
        if validation[variable].isna().any():

            raise ValueError(
                f"Missing categorical values remain "
                f"in validation variable: {variable}"
            )

    return training, validation

# ---------------------------------------
# CONSTRUCT DESIGN MATRICES
# ---------------------------------------

def build_design_matrices(
    training,
    validation,
    formula=MODEL_FORMULA
):

    # Construct training response and predictors
    y_train, X_train = patsy.dmatrices(
        formula,
        data=training,
        return_type="dataframe"
    )

    # Construct validation predictors using
    # the same categorical encoding
    X_validation = patsy.build_design_matrices(
        [X_train.design_info],
        validation,
        return_type="dataframe"
    )[0]

    y_validation = validation["total_sales"].copy()

        # Verify that no validation observations were dropped
    if len(X_validation) != len(validation):

        raise ValueError(
            "Validation design matrix does not contain "
            "all validation observations. "
            f"Expected {len(validation)}, "
            f"received {len(X_validation)}."
        )
    
    if not X_validation.index.equals(validation.index):

        raise ValueError(
            "Validation design matrix indices do not "
            "match the validation dataset."
        )
    
    return (
        y_train,
        X_train,
        y_validation,
        X_validation
    )

# ---------------------------------------
# CALCULATE WEEKLY MAPE
# ---------------------------------------

def calculate_weekly_mape(validation, predictions):

    df = validation.copy()

    df["predicted_sales"] = predictions

    # OLS can produce negative predictions
    df["predicted_sales"] = df["predicted_sales"].clip(
        lower=0
    )

    # Identify Monday-to-Sunday weeks
    df["week"] = df["date"].dt.to_period("W-SUN")

    # Aggregate sales by store and week
    weekly = (
        df.groupby(["store_id", "week"])
        .agg(
            actual_sales=("total_sales", "sum"),
            predicted_sales=("predicted_sales", "sum")
        )
        .reset_index()
    )

    # Exclude weeks with zero actual sales
    weekly = weekly[
        weekly["actual_sales"] > 0
    ].copy()

    # Calculate absolute percentage error
    weekly["percentage_error"] = (
        (
            weekly["actual_sales"]
            - weekly["predicted_sales"]
        ).abs()
        / weekly["actual_sales"]
    ) * 100

    # Mean absolute percentage error
    mape = weekly["percentage_error"].mean()

    return mape, weekly


# ---------------------------------------
# LASSO REGRESSION
# ---------------------------------------

def fit_lasso_model(X_train, y_train, alpha):

    # Patsy already includes an intercept.
    # Remove it because sklearn estimates
    # the intercept separately.

    X = X_train.drop(
        columns="Intercept",
        errors="ignore"
    )

    model = make_pipeline(
        StandardScaler(),
        Lasso(
            alpha=alpha,
            max_iter=100000,
            tol=0.0001
        )
    )

    model.fit(
        X,
        np.asarray(y_train).ravel()
    )

    return model


# ---------------------------------------
# LASSO PREDICTIONS
# ---------------------------------------

def predict_lasso(model, X):

    X = X.drop(
        columns="Intercept",
        errors="ignore"
    )

    predictions = model.predict(X)

    # Sales cannot be negative
    predictions = np.maximum(
        predictions,
        0
    )

    return predictions


# ---------------------------------------
# SELECT LASSO PENALTY
# ---------------------------------------

def tune_lasso(
    X_train,
    y_train,
    training,
    alphas=None
):

    if alphas is None:

        alphas = np.logspace(
            -2,
            3,
            20
        )

    # Ensure chronological ordering
    training = training.sort_values(
        "date"
    ).copy()

    X_train = X_train.loc[
        training.index
    ]

    y_train = y_train.loc[
        training.index
    ]

    # Expanding-window cross-validation
    tscv = TimeSeriesSplit(
        n_splits=3
    )

    tuning_results = []

    for alpha in alphas:

        fold_mapes = []

        for train_idx, test_idx in tscv.split(
            X_train
        ):

            X_fold_train = X_train.iloc[
                train_idx
            ]

            X_fold_test = X_train.iloc[
                test_idx
            ]

            y_fold_train = y_train.iloc[
                train_idx
            ]

            validation_fold = training.iloc[
                test_idx
            ].copy()

            # Fit model on training fold only
            model = fit_lasso_model(
                X_fold_train,
                y_fold_train,
                alpha
            )

            # Predict validation fold
            predictions = predict_lasso(
                model,
                X_fold_test
            )

            # Calculate weekly MAPE
            fold_mape, _ = (
                calculate_weekly_mape(
                    validation_fold,
                    predictions
                )
            )

            if pd.notna(fold_mape):
                fold_mapes.append(
                    fold_mape
                )

        mean_mape = (
            np.mean(fold_mapes)
            if fold_mapes
            else float("inf")
        )

        tuning_results.append({
            "Alpha": alpha,
            "CV Weekly MAPE": mean_mape
        })

    tuning_results = pd.DataFrame(
        tuning_results
    )

    best_row = tuning_results.loc[
        tuning_results["CV Weekly MAPE"].idxmin()
    ]

    best_alpha = float(
        best_row["Alpha"]
    )

    return best_alpha, tuning_results


# ---------------------------------------
# EVALUATE LASSO
# ---------------------------------------

def evaluate_lasso_model(
    X_train,
    y_train,
    training,
    X_validation,
    validation
):

    # Select penalty
    best_alpha, tuning_results = tune_lasso(
        X_train,
        y_train,
        training
    )

    # Fit final model using all training data
    model = fit_lasso_model(
        X_train,
        y_train,
        best_alpha
    )

    # Predict 2025
    predictions = predict_lasso(
        model,
        X_validation
    )

    if len(predictions) != len(validation):
        raise ValueError(
            "LASSO prediction count does not match "
            "validation observations."
        )

    # Calculate validation MAPE
    mape, weekly = calculate_weekly_mape(
        validation,
        predictions
    )

    results = {
        "Best Alpha": best_alpha,
        "Weekly MAPE": mape
    }

    return (
        model,
        results,
        weekly,
        tuning_results
    )

# ---------------------------------------
# FIT FINAL STORE-SPECIFIC LASSO MODEL
# ---------------------------------------

def fit_final_lasso(store_data, alpha):

    store_data = (
        store_data
        .sort_values("date")
        .reset_index(drop=True)
    )

    store_id = store_data["store_id"].iloc[0]
    formula = STORE_FORMULAS[store_id]
    store_train, _ = prepare_categories(
        store_data,
        store_data.copy()
    )

    y_train, X_train = patsy.dmatrices(
        formula,
        data=store_train,
        return_type="dataframe"
    )

    if len(X_train) != len(store_train):
        raise ValueError(
            f"Training observations were dropped "
            f"for store {store_id}."
        )

    model = fit_lasso_model(
        X_train,
        y_train,
        alpha
    )

    return model, X_train.design_info
# ---------------------------------------
# FIT ALL FINAL LASSO MODELS
# ---------------------------------------

def fit_all_final_models(model_data):

    fitted_models = {}
    design_information = {}
    validation_results = []

    training_data, validation_data = split_model_data(
        model_data
    )

    for store_id in sorted(
        model_data["store_id"].unique()
    ):

        store_training = training_data[
            training_data["store_id"] == store_id
        ].copy()
        store_validation = validation_data[
            validation_data["store_id"] == store_id
        ].copy()

        store_training, store_validation = prepare_categories(
            store_training,
            store_validation
        )

        (
            y_train,
            X_train,
            _,
            X_validation
        ) = build_design_matrices(
            store_training,
            store_validation,
            formula=STORE_FORMULAS[store_id]
        )

        (
            _,
            evaluation,
            validation_weekly,
            _
        ) = evaluate_lasso_model(
            X_train,
            y_train,
            store_training,
            X_validation,
            store_validation
        )

        store_data = model_data[
            model_data["store_id"] == store_id
        ].copy()
        model, design_info = fit_final_lasso(
            store_data,
            evaluation["Best Alpha"]
        )

        fitted_models[store_id] = model
        design_information[store_id] = design_info
        validation_results.append({
            "store_id": store_id,
            "Validation Weekly MAPE (%)": evaluation["Weekly MAPE"],
            "Validation Weeks": len(validation_weekly)
        })

    return (
        fitted_models,
        design_information,
        pd.DataFrame(validation_results)
    )


# ---------------------------------------
# GENERATE PRELIMINARY 2026 PREDICTIONS
# ---------------------------------------

def predict_2026_preliminary(
    model,
    design_info,
    future_data
):

    future = future_data.copy()

    # ---------------------------------------
    # 1. PREPARE CATEGORICAL VARIABLES
    # ---------------------------------------

    future["holiday"] = (
        future["holiday"].fillna("None")
    )

    future["event"] = (
        future["event"].fillna("None")
    )

    open_days = future["open"] == 1
    design_data = future.loc[open_days].copy()

    for variable in CATEGORICAL_VARIABLES:

        factor_info = next(
            (
                info
                for factor, info in design_info.factor_infos.items()
                if factor.name() == f"C({variable})"
            ),
            None
        )

        if factor_info is None:
            raise ValueError(
                f"No categorical design information "
                f"found for {variable}."
            )

        levels = factor_info.categories
        unseen = ~design_data[variable].isin(levels)

        if variable == "month":

            available_months = sorted(
                int(month) for month in levels
            )

            if not available_months:
                raise ValueError(
                    "No observed training months."
                )

            design_data[variable] = design_data[variable].map(
                lambda month: (
                    month
                    if month in levels
                    else min(
                        available_months,
                        key=lambda candidate: (
                            abs(candidate - month),
                            candidate
                        )
                    )
                )
            )

        elif variable in ["holiday", "event"]:

            if "None" not in levels:
                raise ValueError(
                    f"No 'None' reference category "
                    f"observed for {variable}."
                )

            design_data[variable] = design_data[variable].map(
                lambda category: (
                    category if category in levels else "None"
                )
            )

        elif unseen.any():
            raise ValueError(
                f"Unseen categories in {variable}: "
                f"{set(design_data.loc[unseen, variable])}"
            )

        design_data[variable] = pd.Categorical(
            design_data[variable],
            categories=levels
        )

        if design_data[variable].isna().any():
            raise ValueError(
                f"Missing categorical values remain "
                f"in forecast variable: {variable}."
            )

    # ---------------------------------------
    # 2. CONSTRUCT 2026 DESIGN MATRIX
    # ---------------------------------------

    if design_data.empty:
        raw_predictions = np.array([])
    else:
        X_future = patsy.build_design_matrices(
            [design_info],
            design_data,
            return_type="dataframe"
        )[0]

        if len(X_future) != len(design_data):
            raise ValueError(
                "Some open 2026 observations were dropped "
                "during design matrix construction."
            )

        X_predict = X_future.drop(
            columns="Intercept",
            errors="ignore"
        )

        raw_predictions = model.predict(
            X_predict
        )

    future["raw_prediction"] = 0.0
    future.loc[open_days, "raw_prediction"] = raw_predictions

    # ---------------------------------------
    # 4. IDENTIFY NEGATIVE PREDICTIONS
    # ---------------------------------------

    future["negative_prediction"] = (
        future["raw_prediction"] < 0
    )

    # ---------------------------------------
    # 5. CLIP NEGATIVE PREDICTIONS
    # ---------------------------------------

    price_multiplier = np.where(
        future["date"] >= PRICE_INCREASE_START_DATE,
        1 + PRICE_INCREASE_RATE,
        1
    )

    future["preliminary_sales"] = (
        future["raw_prediction"].clip(lower=0)
        * price_multiplier
    )

    # ---------------------------------------
    # 6. APPLY STORE CLOSURES
    # ---------------------------------------

    future.loc[
        future["open"] == 0,
        "preliminary_sales"
    ] = 0

    return future


# ---------------------------------------
# PREPARE 2026 FORECAST PREDICTORS
# ---------------------------------------

def prepare_2026_predictors(sales, calendar):

    # Preserve original inputs
    history = sales.copy()
    future = calendar.copy()

    # ---------------------------------------
    # 1. DATE VARIABLES
    # ---------------------------------------

    history["date"] = pd.to_datetime(
        history["date"]
    )

    future["date"] = pd.to_datetime(
        future["date"]
    )

    future["month"] = future["date"].dt.month

    future["day_of_week"] = (
        future["date"].dt.day_name()
    )

    future["time_trend"] = (
        future["date"]
        - pd.Timestamp("2022-01-01")
    ).dt.days

    # ---------------------------------------
    # 2. HISTORICAL REGIONAL WEATHER
    # ---------------------------------------

    # One regional weather observation per date
    daily_weather = (
        history
        .groupby("date", as_index=False)
        .agg(
            temp_high_c=("temp_high_c", "mean"),
            precip_mm=("precip_mm", "mean")
        )
    )

    # Identify calendar day
    daily_weather["month"] = (
        daily_weather["date"].dt.month
    )

    daily_weather["day"] = (
        daily_weather["date"].dt.day
    )

    # ---------------------------------------
    # 3. TYPICAL WEATHER BY CALENDAR DAY
    # ---------------------------------------

    typical_weather = (
        daily_weather
        .groupby(["month", "day"], as_index=False)
        .agg(
            temp_high_c=("temp_high_c", "mean"),
            precip_mm=("precip_mm", "mean")
        )
    )

    # ---------------------------------------
    # 4. MERGE WEATHER INTO 2026 CALENDAR
    # ---------------------------------------

    future["day"] = future["date"].dt.day

    future = future.merge(
        typical_weather,
        on=["month", "day"],
        how="left",
        validate="many_to_one"
    )
    

    # Remove temporary variable
    future = future.drop(
        columns=["day"]
    )

    # ---------------------------------------
    # 5. CATEGORICAL VARIABLES
    # ---------------------------------------

    future["holiday"] = (
        future["holiday"].fillna("None")
    )

    future["event"] = (
        future["event"].fillna("None")
    )

    # ---------------------------------------
    # 6. SORT AND VALIDATE
    # ---------------------------------------

    future = future.sort_values(
        ["date", "store_id"]
    ).reset_index(drop=True)

    if len(future) != len(calendar):

        raise ValueError(
            "The 2026 predictor dataset does not "
            "match the calendar row count."
        )

    required_columns = [
        "date",
        "store_id",
        "open",
        "month",
        "day_of_week",
        "holiday",
        "event",
        "brock_session",
        "promo",
        "temp_high_c",
        "precip_mm",
        "time_trend"
    ]

    if future[required_columns].isna().any().any():

        raise ValueError(
            "Missing values remain in the "
            "2026 predictor dataset."
        )

    return future


def adjust_summer_temperature(
    forecast_predictors,
    temperature_change_c
):

    adjusted = forecast_predictors.copy()
    summer_dates = adjusted["date"].dt.month.isin([6, 7, 8])
    adjusted.loc[summer_dates, "temp_high_c"] += (
        temperature_change_c
    )
    return adjusted


# ---------------------------------------
# PREDICT ALL STORES FOR 2026
# ---------------------------------------

def predict_all_stores_2026(
    fitted_models,
    design_information,
    forecast_predictors
):

    predictions = []

    for store_id in sorted(
        forecast_predictors["store_id"].unique()
    ):

        store_future = forecast_predictors[
            forecast_predictors["store_id"] == store_id
        ].copy()

        store_predictions = predict_2026_preliminary(
            model=fitted_models[store_id],
            design_info=design_information[store_id],
            future_data=store_future
        )

        predictions.append(
            store_predictions
        )

    forecast = pd.concat(
        predictions,
        ignore_index=True
    )

    forecast = forecast.sort_values(
        ["date", "store_id"]
    ).reset_index(drop=True)

    return forecast


# ---------------------------------------
# FINAL LASSO TRAINING: 2022-2025
# ---------------------------------------

if __name__ == "__main__":

    from data_utils import load_data, clean_data

    sales_raw, _, _ = load_data()
    model_data = prepare_model_data(clean_data(sales_raw))
    _, _, validation_results = fit_all_final_models(model_data)

    print(
        validation_results.to_string(
            index=False,
            float_format=lambda value: f"{value:.2f}"
        )
    )
