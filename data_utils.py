# functions for universal data handling
import pandas as pd
import streamlit as st


@st.cache_data
def load_data():

    sales = pd.read_csv(
        "data/gull_grind_daily_sales.csv",
        parse_dates=["date"]
    )

    stores = pd.read_csv(
        "data/gull_grind_stores.csv"
    )

    calendar = pd.read_csv(
        "data/gull_grind_calendar_2026.csv",
        parse_dates=["date"]
    )

    return sales, stores, calendar

# data cleaning and data reports
def clean_data(df):

    df = df.copy()

    # Calendar variables
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.day_name()

    # ---------------------------------------
    # 1. Missingness indicators
    # ---------------------------------------

    variables = [
        "temp_high_c",
        "customers",
        "coffee_sales",
        "ice_cream_sales",
        "food_sales",
        "total_sales"
    ]

    for var in variables:
        df[f"{var}_missing"] = (
            df[var].isna().astype(int)
        )

    # ---------------------------------------
    # 2. Temperature interpolation
    # ---------------------------------------

    # Extract one temperature per date
    daily_temp = (
        df.groupby("date")["temp_high_c"]
        .mean()
        .sort_index()
    )

    # Interpolate missing temperatures
    daily_temp = daily_temp.interpolate(
        method="time",
        limit_direction="both"
    )

    # Apply interpolated temperatures
    # consistently across all stores
    df["temp_high_c"] = df["date"].map(daily_temp)

    # ---------------------------------------
    # 3. Conditional median imputation
    # ---------------------------------------

    sales_variables = [
        "customers",
        "coffee_sales",
        "ice_cream_sales",
        "food_sales"
    ]

    for var in sales_variables:

        # Only observed, open-day values
        reference = df[
            (df["open"] == 1) &
            (df[f"{var}_missing"] == 0)
        ]

        # Store, month, weekday median
        medians = (
            reference.groupby(
                ["store_id", "month", "day_of_week"]
            )[var].median()
        )

        # Store-month fallback
        fallback = (
            reference.groupby(
                ["store_id", "month"]
            )[var].median()
        )

        # Store-level fallback
        store_median = (
            reference.groupby("store_id")[var]
            .median()
        )

        # Identify missing observations
        missing = df[
            (df[f"{var}_missing"] == 1) &
            (df["open"] == 1)
        ].index

        for idx in missing:

            row = df.loc[idx]

            key = (
                row["store_id"],
                row["month"],
                row["day_of_week"]
            )

            value = medians.get(key, float("nan"))

            if pd.isna(value):
                value = fallback.get(
                    (row["store_id"], row["month"]),
                    float("nan")
                )

            if pd.isna(value):
                value = store_median.get(
                    row["store_id"],
                    float("nan")
                )

            df.loc[idx, var] = value

    # ---------------------------------------
    # 4. Recalculate missing total sales
    # ---------------------------------------

    missing_totals = df["total_sales_missing"] == 1

    df.loc[missing_totals, "total_sales"] = (
        df.loc[missing_totals, "coffee_sales"] +
        df.loc[missing_totals, "ice_cream_sales"] +
        df.loc[missing_totals, "food_sales"]
    )

    # ---------------------------------------
    # 5. EFFICIENCY VARIABLES
    # ---------------------------------------

    # Sales per customer by product category
    sales_variables = [
        "total_sales",
        "coffee_sales",
        "ice_cream_sales",
        "food_sales"
    ]

    for var in sales_variables:

        df[f"{var}_per_customer"] = (
            df[var] / df["customers"].replace(0, float("nan"))
        )

    # Customers per staff hour
    df["customers_per_staff_hour"] = (
        df["customers"] /
        df["staff_hours"].replace(0, float("nan"))
    )

    return df

def get_operating_report(df):

    report = (
        df.groupby(["store_id", "store_name"])
        .agg(
            recorded_days=("open", "size"),
            open_days=("open", "sum")
        )
        .reset_index()
    )

    report["closed_days"] = (
        report["recorded_days"] - report["open_days"]
    )

    report["percent_closed"] = (
        100 * report["closed_days"]
        / report["recorded_days"]
    ).round(2)

    return report

def get_missing_report(df):

    # Variables where missing values represent
    # genuinely unavailable measurements
    variables = [
        "temp_high_c",
        "precip_mm",
        "customers",
        "coffee_sales",
        "ice_cream_sales",
        "food_sales",
        "total_sales",
        "staff_hours"
    ]

    report = pd.DataFrame({
        "Variable": variables,
        "Missing Count": df[variables].isna().sum().values,
        "Missing (%)": (
            df[variables].isna().mean().values * 100
        ).round(2)
    })

    return report

# Overview tab
def get_summary_metrics(df):

    # Only open days
    open_data = df[df["open"] == 1]

    total_sales = open_data["total_sales"].sum()

    total_customers = open_data["customers"].sum()

    total_staff_hours = open_data["staff_hours"].sum()

    sales_per_customer = (
        total_sales / total_customers
        if total_customers > 0 else float("nan")
    )

    customers_per_staff_hour = (
        total_customers / total_staff_hours
        if total_staff_hours > 0 else float("nan")
    )

    return {
        "total_sales": total_sales,
        "total_customers": total_customers,
        "sales_per_customer": sales_per_customer,
        "customers_per_staff_hour": customers_per_staff_hour
    }