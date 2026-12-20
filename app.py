import streamlit as st
import pandas as pd
from data_utils import (
    load_data, 
    clean_data,
    get_summary_metrics
)


st.set_page_config(
    page_title="Gull & Grind Dashboard",
    layout="wide"
)
st.title("Gull & Grind Café & Creamery")

# Load datasets
sales_raw, stores, calendar = load_data()

# Create working copy
sales = clean_data(sales_raw)

# ---------------------------------------
# GLOBAL FILTERS
# ---------------------------------------

st.sidebar.header("Global Filters")

# Store selection
store_options = sorted(sales["store_name"].unique())

selected_stores = st.sidebar.multiselect(
    "Select Stores",
    options=store_options,
    default=["Brock University Campus"]
)
if not selected_stores:
    st.warning("Please select at least one store.")
    st.stop()
    
# Date range
min_date = sales["date"].min().date()
max_date = sales["date"].max().date()

selected_dates = st.sidebar.date_input(
    "Select Date Range",
    value=(
        pd.Timestamp("2025-01-01").date(),
        pd.Timestamp("2025-12-31").date()
    ),
    min_value=min_date,
    max_value=max_date
)

# Measure selection
measure_options = {
    "Total Sales ($)": "total_sales",
    "Coffee Sales ($)": "coffee_sales",
    "Ice Cream Sales ($)": "ice_cream_sales",
    "Food Sales ($)": "food_sales",
    "Customers": "customers"
}

selected_measure = st.sidebar.selectbox(
    "Select Measure",
    options=list(measure_options.keys())
)

measure_column = measure_options[selected_measure]

# ---------------------------------------
# FILTER HISTORICAL DATA
# ---------------------------------------

filtered_sales = sales[
    sales["store_name"].isin(selected_stores)
].copy()

# Apply date range
if len(selected_dates) == 2:

    start_date, end_date = selected_dates

    filtered_sales = filtered_sales[
        (filtered_sales["date"].dt.date >= start_date) &
        (filtered_sales["date"].dt.date <= end_date)
    ]

else:
    st.info("Select both a start and end date.")
    st.stop()

# ---------------------------------------
# YEAR-OVER-YEAR COMPARISON
# ---------------------------------------

current_metrics = get_summary_metrics(filtered_sales)

start = pd.Timestamp(start_date)
end = pd.Timestamp(end_date)

# Only compare periods of one year or less
valid_duration = (
    start <= end
    and end < start + pd.DateOffset(years=1)
)

comparison_available = False
previous_metrics = None

if valid_duration:

    previous_start = start - pd.DateOffset(years=1)
    previous_end = end - pd.DateOffset(years=1)

    # Retrieve equivalent previous-year observations
    previous_sales = sales[
        (sales["store_name"].isin(selected_stores)) &
        (sales["date"] >= previous_start) &
        (sales["date"] <= previous_end)
    ].copy()

    # Check that all selected stores have complete
    # records for the previous comparison period
    expected_dates = pd.date_range(
        previous_start,
        previous_end,
        freq="D"
    )

    expected_index = pd.MultiIndex.from_product(
        [selected_stores, expected_dates],
        names=["store_name", "date"]
    )

    actual_index = pd.MultiIndex.from_frame(
        previous_sales[["store_name", "date"]]
    )

    comparison_available = (
        len(expected_index.difference(actual_index)) == 0
    )

    if comparison_available:
        previous_metrics = get_summary_metrics(previous_sales)


def percent_change(current, previous):

    if pd.isna(previous) or previous == 0:
        return None

    return 100 * (current - previous) / previous


def get_delta(metric):

    if not comparison_available:
        return None

    change = percent_change(
        current_metrics[metric],
        previous_metrics[metric]
    )

    if change is None:
        return None

    return f"{change:+.1f}%"


# Create dashboard tabs
tabs = st.tabs([
    "Overview",
    "Sales Trends",
    "Sales Patterns",
    "Weather Analysis",
    "Store Efficiency",
    "Forecasting"
])


# TAB 1: OVERVIEW
with tabs[0]:
 
    st.header("Overview")
 
    st.write(
        "Summary of historical performance "
        "for the selected stores and date range."
    )
 
    # ---------------------------------------
    # SUMMARY METRICS
    # ---------------------------------------
 
    col1, col2, col3, col4 = st.columns(4)
 
    with col1:
        st.metric(
            label="Total Sales",
            value=f"${current_metrics['total_sales']:,.0f}",
            delta=get_delta("total_sales")
        )
 
    with col2:
        st.metric(
            label="Total Customers",
            value=f"{current_metrics['total_customers']:,.0f}",
            delta=get_delta("total_customers")
        )
 
    with col3:
        st.metric(
            label="Sales per Customer",
            value=f"${current_metrics['sales_per_customer']:,.2f}",
            delta=get_delta("sales_per_customer")
        )
 
    with col4:
        st.metric(
            label="Customers per Staff Hour",
            value=f"{current_metrics['customers_per_staff_hour']:,.2f}",
            delta=get_delta("customers_per_staff_hour")
        )
 
    # ---------------------------------------
    # YEAR-OVER-YEAR EXPLANATION
    # ---------------------------------------
 
    if not valid_duration:
 
        st.caption(
            "Year-over-year comparisons are available "
            "only for date ranges of one year or less."
        )
 
    elif not comparison_available:
 
        st.caption(
            "Year-over-year comparisons are unavailable "
            "because the equivalent previous-year "
            "observations are incomplete."
        )
 
    else:
 
        st.caption(
            "Percentage changes compare the selected "
            "period with the equivalent period "
            "one year earlier."
        )
 
    # ---------------------------------------
    # STORE LOCATIONS
    # ---------------------------------------
 
    st.subheader("Store Locations")
 
    map_data = stores[
        stores["store_name"].isin(selected_stores)
    ].copy()
 
    st.map(
        map_data,
        latitude="latitude",
        longitude="longitude",
        zoom=10
    )
 
    st.caption(
        "Map showing the locations of the selected "
        "Gull & Grind stores in the Niagara region."
    )


# TAB 2: SALES TRENDS
with tabs[1]:

    st.header("Sales Trends")


# TAB 3: SALES PATTERNS
with tabs[2]:

    st.header("Sales Patterns")


# TAB 4: WEATHER ANALYSIS
with tabs[3]:

    st.header("Weather Analysis")


# TAB 5: STORE EFFICIENCY
with tabs[4]:

    st.header("Store Efficiency")


# TAB 6: FORECASTING
with tabs[5]:

    st.header("Forecasting")
