import streamlit as st
import pandas as pd

from data_utils import (
    load_data,
    clean_data,
    get_operating_report,
    get_missing_report
)


st.title("About the Data")

st.write(
    """
    This dashboard uses simulated daily sales data from
    Gull & Grind Café & Creamery, a fictional chain of
    five stores in the Niagara region.

    The historical dataset covers January 1, 2022,
    through December 31, 2025.

    This page documents store operating schedules,
    missing observations, and the methods used to
    handle incomplete data.
    """
)

# Load original datasets
sales_raw, stores, calendar = load_data()

sales = clean_data(sales_raw)

# opened/closed days report
st.header("1. Store Operating Days")

operating_report = get_operating_report(sales_raw)

st.dataframe(
    operating_report,
    hide_index=True,
    use_container_width=True,
    column_config={
        "store_id": "Store ID",
        "store_name": "Store",
        "recorded_days": "Recorded Days",
        "open_days": "Open Days",
        "closed_days": "Closed Days",
        "percent_closed": st.column_config.NumberColumn(
            "Closed (%)",
            format="%.2f%%"
        )
    }
)

st.write(
    """
    Dates before a store opened are not counted as
    closures. This is particularly relevant for the
    Niagara Falls location, which opened in May 2024.
    """
)

# missing data report
st.header("2. Missing Data")

missing_report = get_missing_report(sales_raw)

st.dataframe(
    missing_report,
    hide_index=True,
    use_container_width=True,
    column_config={
        "Missing (%)": st.column_config.NumberColumn(
            "Missing (%)",
            format="%.2f%%"
        )
    }
)

st.header("3. Missing Data Handling")

st.subheader("Missing Temperature")

st.write(
    """
    Missing temperature observations are estimated
    using time-based linear interpolation between
    neighbouring observed dates.

    Since temperature is recorded regionally,
    interpolation is performed using one temperature
    observation per calendar date.

    The resulting estimates are applied consistently
    across all stores.

    Original missing observations are identified
    using binary missingness indicators.
    """
)

st.subheader("Missing Sales and Customers")

st.write(
    """
    Missing sales and customer observations are
    estimated using conditional median imputation.

    Medians are calculated from observed values
    on days when the corresponding store was open.

    The preferred comparison group consists of
    observations from the same store, month and
    weekday.

    When this group contains no observations,
    the store-month median is used.

    If necessary, the overall store median
    provides a final fallback.

    Missing total sales are reconstructed from
    the three imputed sales categories.
    """
)

st.subheader("Missingness Indicators")

st.write(
    """
    Binary missingness indicators are created
    before imputation.

    Each indicator equals 1 when the original
    measurement was missing and 0 otherwise.

    These indicators remain in the cleaned
    dataset, allowing imputed observations
    to be identified during analysis.
    """
)


