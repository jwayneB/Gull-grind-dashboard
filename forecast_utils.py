import pandas as pd
import numpy as np
import patsy 
import statsmodels.api as sm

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

CONTINUOUS_VARIABLES = [
    "promo",
    "temp_high_c",
    "precip_mm",
    "time_trend"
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
# MODEL C: POOLED TOURIST-STORE OLS MODEL
# ---------------------------------------

POOLED_FORMULA = """
total_sales ~
    C(store_id) +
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


# ---------------------------------------
# PREPARE CATEGORICAL LEVELS
# ---------------------------------------

def prepare_categories(training, validation):

    training = training.copy()
    validation = validation.copy()

    unseen_categories = []

    for variable in CATEGORICAL_VARIABLES:

        # ---------------------------------------
        # IDENTIFY TRAINING CATEGORIES
        # ---------------------------------------

        levels = sorted(
            training[variable].dropna().unique()
        )

        # ---------------------------------------
        # IDENTIFY UNSEEN VALIDATION CATEGORIES
        # ---------------------------------------

        unseen = (
            set(validation[variable].dropna().unique())
            - set(levels)
        )

        for category in sorted(unseen):

            unseen_categories.append({
                "Variable": variable,
                "Unseen Category": category
            })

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

    return training, validation, unseen_categories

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
# DESIGN MATRIX DIAGNOSTICS
# ---------------------------------------

def inspect_design_matrix(X):

    n_observations, n_predictors = X.shape

    matrix_rank = np.linalg.matrix_rank(
        X.to_numpy()
    )

    return {
        "Observations": n_observations,
        "Predictors": n_predictors,
        "Matrix Rank": matrix_rank,
        "Full Rank": matrix_rank == n_predictors,
        "Redundant Columns": n_predictors - matrix_rank
    }

# ---------------------------------------
# FIT OLS REGRESSION
# ---------------------------------------

def fit_ols_model(y_train, X_train):

    model = sm.OLS(
        y_train,
        X_train
    ).fit()

    return model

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
# EVALUATE OLS MODEL
# ---------------------------------------

def evaluate_ols_model(
    y_train,
    X_train,
    validation,
    X_validation
):

    # Fit regression
    model = fit_ols_model(
        y_train,
        X_train
    )

    # Predict validation sales
    predictions = model.predict(
        X_validation
    )

    # Calculate weekly MAPE
    mape, weekly = calculate_weekly_mape(
        validation,
        predictions
    )

    # Extract coefficients
    coefficients = pd.DataFrame({
        "Variable": model.params.index,
        "Coefficient": model.params.values
    })

    # Summary statistics
    results = {
        "Adjusted R2": model.rsquared_adj,
        "Weekly MAPE": mape,
        "Training Observations": int(model.nobs),
        "Predictors": X_train.shape[1]
    }

    return model, results, coefficients, weekly


# ---------------------------------------
# COMPARE SEPARATE AND POOLED OLS MODELS
# ---------------------------------------

if __name__ == "__main__":

    from data_utils import load_data, clean_data

    # ---------------------------------------
    # 1. LOAD AND PREPARE DATA
    # ---------------------------------------

    sales_raw, stores, calendar = load_data()

    sales = clean_data(sales_raw)

    model_data = prepare_model_data(sales)

    training, validation = split_model_data(
        model_data
    )

    tourist_stores = ["S03", "S05"]

    comparison_results = []

    # ---------------------------------------
    # 2. SEPARATE OLS MODELS
    # ---------------------------------------

    print("\n" + "=" * 60)
    print("SEPARATE TOURIST-STORE MODELS")
    print("=" * 60)

    for store_id in tourist_stores:

        store_train = training[
            training["store_id"] == store_id
        ].copy()

        store_validation = validation[
            validation["store_id"] == store_id
        ].copy()

        # Prepare categorical variables
        (
            store_train,
            store_validation,
            unseen
        ) = prepare_categories(
            store_train,
            store_validation
        )

        # Niagara Falls: no time trend
        if store_id == "S05":

            formula = MODEL_B_FORMULA

        else:

            formula = MODEL_FORMULA

        # Construct design matrices
        (
            y_train,
            X_train,
            y_validation,
            X_validation
        ) = build_design_matrices(
            store_train,
            store_validation,
            formula=formula
        )

        # Fit and evaluate OLS
        (
            model,
            results,
            coefficients,
            weekly
        ) = evaluate_ols_model(
            y_train,
            X_train,
            store_validation,
            X_validation
        )

        comparison_results.append({
            "Model": "Separate OLS",
            "Store": store_id,
            "Adjusted R2": results["Adjusted R2"],
            "Weekly MAPE": results["Weekly MAPE"]
        })

        print(f"\nStore: {store_id}")

        print(
            f"Adjusted R²: "
            f"{results['Adjusted R2']:.4f}"
        )

        print(
            f"Weekly MAPE: "
            f"{results['Weekly MAPE']:.2f}%"
        )

    # ---------------------------------------
    # 3. PREPARE POOLED TOURIST DATA
    # ---------------------------------------

    pooled_train = training[
        training["store_id"].isin(tourist_stores)
    ].copy()

    pooled_validation = validation[
        validation["store_id"].isin(tourist_stores)
    ].copy()

    # Ensure consistent row ordering
    pooled_train = pooled_train.sort_values(
        ["store_id", "date"]
    ).reset_index(drop=True)

    pooled_validation = pooled_validation.sort_values(
        ["store_id", "date"]
    ).reset_index(drop=True)

    # Prepare categorical variables
    (
        pooled_train,
        pooled_validation,
        unseen
    ) = prepare_categories(
        pooled_train,
        pooled_validation
    )

    # ---------------------------------------
    # 4. CONSTRUCT POOLED DESIGN MATRICES
    # ---------------------------------------

    (
        y_train,
        X_train,
        y_validation,
        X_validation
    ) = build_design_matrices(
        pooled_train,
        pooled_validation,
        formula=POOLED_FORMULA
    )

    # Check matrix rank
    diagnostics = inspect_design_matrix(
        X_train
    )

    print("\n" + "=" * 60)
    print("POOLED TOURIST-STORE MODEL")
    print("=" * 60)

    print("\nDesign Matrix Diagnostics:")

    for key, value in diagnostics.items():
        print(f"{key}: {value}")

    if not diagnostics["Full Rank"]:
        raise ValueError(
            "Pooled design matrix is not full rank."
        )

    # ---------------------------------------
    # 5. FIT POOLED OLS
    # ---------------------------------------

    pooled_model = fit_ols_model(
        y_train,
        X_train
    )

    print(
        f"\nPooled Adjusted R²: "
        f"{pooled_model.rsquared_adj:.4f}"
    )

    # ---------------------------------------
    # 6. GENERATE VALIDATION PREDICTIONS
    # ---------------------------------------

    pooled_predictions = (
        pooled_model.predict(X_validation)
        .clip(lower=0)
        .to_numpy()
    )

    # Verify prediction count
    if len(pooled_predictions) != len(pooled_validation):

        raise ValueError(
            "Prediction count does not match "
            "validation observations."
        )

    pooled_validation = pooled_validation.copy()

    pooled_validation["predicted_sales"] = (
        pooled_predictions
    )

    # ---------------------------------------
    # 7. EVALUATE EACH STORE
    # ---------------------------------------

    for store_id in tourist_stores:

        store_results = pooled_validation[
            pooled_validation["store_id"] == store_id
        ].copy()

        mape, weekly = calculate_weekly_mape(
            store_results,
            store_results["predicted_sales"]
        )

        comparison_results.append({
            "Model": "Pooled OLS",
            "Store": store_id,
            "Adjusted R2": pooled_model.rsquared_adj,
            "Weekly MAPE": mape
        })

        print(f"\nStore: {store_id}")

        print(
            f"Weekly MAPE: {mape:.2f}%"
        )

    # ---------------------------------------
    # 8. DISPLAY COMPARISON
    # ---------------------------------------

    comparison = pd.DataFrame(
        comparison_results
    )

    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    print(
        comparison.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # ---------------------------------------
    # 9. COMPARE WEEKLY MAPE
    # ---------------------------------------

    mape_comparison = comparison.pivot(
        index="Store",
        columns="Model",
        values="Weekly MAPE"
    )

    mape_comparison["Improvement"] = (
        mape_comparison["Separate OLS"]
        - mape_comparison["Pooled OLS"]
    )

    print("\nWeekly MAPE Comparison:")

    print(
        mape_comparison.to_string(
            float_format=lambda x: f"{x:.2f}"
        )
    )
