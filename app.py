import streamlit as st
import pandas as pd
import plotly.express as px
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

    st.header("Trends")

    st.write(
        "Explore historical sales and customer trends "
        "across Gull & Grind locations."
    )

    # ---------------------------------------
    # AGGREGATION SELECTION
    # ---------------------------------------

    aggregation = st.selectbox(
        "Select Time Aggregation",
        options=["Daily", "Weekly", "Monthly"],
        index=2
    )

    # Define aggregation frequencies
    frequency_options = {
        "Daily": "D",
        "Weekly": "W-SUN",
        "Monthly": "MS"
    }

    frequency = frequency_options[aggregation]

    # ---------------------------------------
    # AGGREGATE DATA
    # ---------------------------------------

    trends_data = (
        filtered_sales
        .groupby(
            [
                "store_name",
                pd.Grouper(
                    key="date",
                    freq=frequency
                )
            ]
        )[measure_column]
        .sum()
        .reset_index()
    )

    # ---------------------------------------
    # CREATE LINE CHART
    # ---------------------------------------

    fig = px.line(
        trends_data,
        x="date",
        y=measure_column,
        color="store_name",
        markers=True,
        title=f"{aggregation} {selected_measure} by Store",
        labels={
            "date": "Date",
            measure_column: selected_measure,
            "store_name": "Store"
        }
    )

    fig.update_layout(
        hovermode="x unified",
        legend_title_text="Store"
    )

    # ---------------------------------------
    # DISPLAY CHART
    # ---------------------------------------

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # ---------------------------------------
    # EXPLANATION
    # ---------------------------------------

    st.caption(
        f"Each line represents a store's {aggregation.lower()} "
        f"total for {selected_measure.lower()}. "
        "Higher points indicate greater sales or customer "
        "activity during that period. "
        "Closed days contribute zero to the totals."
    )

    st.caption(
      "Note: If the selected date range begins or ends "
      "partway through a week or month, the corresponding "       
      "total includes only dates within the selected range."
    )


# TAB 3: SALES PATTERNS
with tabs[2]:

    st.header("Patterns")

    st.write(
        "Explore how average daily sales and customer "
        "activity vary across weekdays, months, holidays, "
        "regional festivals, and Brock University's "
        "academic calendar."
    )

    # ---------------------------------------
    # 1. OPEN DAYS ONLY
    # ---------------------------------------

    patterns_data = filtered_sales[
        filtered_sales["open"] == 1
    ].copy()

    # ---------------------------------------
    # 2. PATTERN SELECTION
    # ---------------------------------------

    pattern_options = {
        "Day of Week": "day_of_week",
        "Month": "month",
        "Holiday": "holiday",
        "Festival": "event",
        "Brock Session": "brock_session"
    }

    selected_pattern = st.selectbox(
        "Select Pattern",
        options=list(pattern_options.keys()),
        index=0
    )

    pattern_column = pattern_options[selected_pattern]

    # ---------------------------------------
    # 3. PREPARE CATEGORICAL VARIABLES
    # ---------------------------------------

    # Blank holiday and festival values indicate
    # days without a recorded holiday or event.

    patterns_data["holiday"] = (
        patterns_data["holiday"].fillna("No Holiday")
    )

    patterns_data["event"] = (
        patterns_data["event"].fillna("No Festival")
    )

    # Convert months to readable names
    patterns_data["month_name"] = (
        patterns_data["date"].dt.month_name()
    )

    if selected_pattern == "Month":
        pattern_column = "month_name"

    # ---------------------------------------
    # 4. CALCULATE AVERAGE OPEN-DAY ACTIVITY
    # ---------------------------------------

    patterns_summary = (
        patterns_data
        .groupby(
            ["store_name", pattern_column],
            as_index=False
        )
        .agg(
            total_measure=(measure_column, "sum"),
            open_days=("date", "count")
        )
    )

    patterns_summary["average_measure"] = (
        patterns_summary["total_measure"]
        / patterns_summary["open_days"]
    )

    # ---------------------------------------
    # 5. ORDER CATEGORIES
    # ---------------------------------------

    category_orders = {}

    if selected_pattern == "Day of Week":

        category_orders[pattern_column] = [
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday"
        ]

    elif selected_pattern == "Month":

        category_orders[pattern_column] = [
            "January",
            "February",
            "March",
            "April",
            "May",
            "June",
            "July",
            "August",
            "September",
            "October",
            "November",
            "December"
        ]

    # ---------------------------------------
    # 6. SET AXIS UNITS
    # ---------------------------------------

    if measure_column == "customers":

        y_label = "Average Customers per Open Day"

        hover_format = ":,.1f"

    else:

        y_label = "Average Sales per Open Day (CAD)"

        hover_format = ":$,.2f"

    # ---------------------------------------
    # 7. CREATE BAR CHART
    # ---------------------------------------

    fig = px.bar(
        patterns_summary,
        x=pattern_column,
        y="average_measure",
        color="store_name",
        barmode="group",
        title=(
            f"Average Open-Day {selected_measure} "
            f"by {selected_pattern}"
        ),
        labels={
            pattern_column: selected_pattern,
            "average_measure": y_label,
            "store_name": "Store"
        },
        category_orders=category_orders,
        hover_data={
            "average_measure": hover_format,
            "open_days": True,
            "total_measure": False
        }
    )

    fig.update_layout(
        xaxis_title=selected_pattern,
        yaxis_title=y_label,
        legend_title_text="Store",
        hovermode="closest"
    )

    # ---------------------------------------
    # 8. DISPLAY CHART
    # ---------------------------------------

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # ---------------------------------------
    # 9. INTERPRETATION
    # ---------------------------------------

    st.caption(
        f"Each bar represents the average {selected_measure.lower()} "
        f"per open day for a particular {selected_pattern.lower()} "
        "category. Taller bars indicate greater average activity. "
        "Closed days are excluded from these calculations."
    )

    
    # ---------------------------------------
    # 10. DISPLAY SUMMARY TABLE
    # ---------------------------------------

    with st.expander("View Pattern Summary Data"):

        summary_table = patterns_summary.copy()

        # Sort weekdays chronologically
        if selected_pattern == "Day of Week":

            day_order = [
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
                "Sunday"
            ]

            summary_table[pattern_column] = pd.Categorical(
                summary_table[pattern_column],
                categories=day_order,
                ordered=True
            )

        # Sort months chronologically
        elif selected_pattern == "Month":

            month_order = [
                "January",
                "February",
                "March",
                "April",
                "May",
                "June",
                "July",
                "August",
                "September",
                "October",
                "November",
                "December"
            ]

            summary_table[pattern_column] = pd.Categorical(
                summary_table[pattern_column],
                categories=month_order,
                ordered=True
            )

        # Sort by store, then category
        summary_table = summary_table.sort_values(
            ["store_name", pattern_column]
        )

        st.dataframe(
            summary_table.rename(
                columns={
                    "store_name": "Store",
                    pattern_column: selected_pattern,
                    "total_measure": "Total",
                    "open_days": "Open Days",
                    "average_measure": "Average per Open Day"
                }
            ),
            hide_index=True,
            use_container_width=True
        )


# TAB 4: WEATHER ANALYSIS
with tabs[3]:

    st.header("Weather Analysis")

    st.write(
        "Explore how temperature and precipitation "
        "relate to sales and customer activity across "
        "Gull & Grind locations."
    )

    # ---------------------------------------
    # 1. PREPARE DATA
    # ---------------------------------------

    # Only include days when stores were open
    weather_data = filtered_sales[
        filtered_sales["open"] == 1
    ].copy()

    # Identify wet and dry days
    weather_data["precipitation_category"] = (
        weather_data["precip_mm"]
        .apply(
            lambda x: "Wet" if x > 0 else "Dry"
        )
    )

    # Define units for the selected measure
    if measure_column == "customers":

        y_label = "Customers (transactions)"

        average_label = (
            "Average Customers per Open Day"
        )

    else:

        y_label = "Sales (CAD)"

        average_label = (
            "Average Sales per Open Day (CAD)"
        )

    # ---------------------------------------
    # 2. TEMPERATURE ANALYSIS
    # ---------------------------------------

    st.subheader("Temperature and Activity")

    st.write(
        "Examine how the selected measure changes "
        "with daily high temperature."
    )

    # Option to display a trend line
    show_trendline = st.checkbox(
        "Show Linear Trend Line",
        value=True
    )

    # Use originally observed temperatures only
    temperature_data = weather_data[
        weather_data["temp_high_c_missing"] == 0
    ].copy()

    # Create scatter plot
    fig_temp = px.scatter(
        temperature_data,
        x="temp_high_c",
        y=measure_column,
        color="store_name",
        trendline=(
            "ols" if show_trendline else None
        ),
        title=(
            f"{selected_measure} vs. Daily High Temperature"
        ),
        labels={
            "temp_high_c": "Daily High Temperature (°C)",
            measure_column: y_label,
            "store_name": "Store"
        },
        hover_data={
            "date": True,
            "store_name": False,
            "temp_high_c": ":.1f",
            measure_column: ":.2f"
        },
        opacity=0.6
    )

    fig_temp.update_layout(
        xaxis_title="Daily High Temperature (°C)",
        yaxis_title=y_label,
        legend_title_text="Store"
    )

    st.plotly_chart(
        fig_temp,
        use_container_width=True
    )

    st.caption(
        "Each point represents one open store-day. "
        "The horizontal axis shows the daily high "
        "temperature, while the vertical axis shows "
        f"{selected_measure.lower()}. "
        "An upward trend suggests greater activity "
        "at higher temperatures, while a downward "
        "trend suggests the opposite."
    )

    st.caption(
        "Originally missing temperatures are excluded "
        "from this chart. Trend lines describe associations "
        "and do not establish causation."
    )

    # ---------------------------------------
    # 3. PRECIPITATION ANALYSIS
    # ---------------------------------------

    st.subheader("Wet vs. Dry Days")

    st.write(
        "Compare average activity on days with "
        "and without recorded precipitation."
    )

    # Calculate average activity per open day
    precipitation_summary = (
        weather_data
        .groupby(
            ["store_name", "precipitation_category"],
            as_index=False
        )
        .agg(
            average_measure=(measure_column, "mean"),
            open_days=("date", "count")
        )
    )

    # Create grouped bar chart
    fig_precip = px.bar(
        precipitation_summary,
        x="precipitation_category",
        y="average_measure",
        color="store_name",
        barmode="group",
        title=(
            f"Average Open-Day {selected_measure}: "
            "Wet vs. Dry Days"
        ),
        labels={
            "precipitation_category": "Precipitation",
            "average_measure": average_label,
            "store_name": "Store"
        },
        category_orders={
            "precipitation_category": ["Dry", "Wet"]
        },
        hover_data={
            "average_measure": ":,.2f",
            "open_days": True
        }
    )

    fig_precip.update_layout(
        xaxis_title="Precipitation Category",
        yaxis_title=average_label,
        legend_title_text="Store"
    )

    st.plotly_chart(
        fig_precip,
        use_container_width=True
    )

    st.caption(
        "Each bar represents average activity per "
        "open day under the corresponding precipitation "
        "condition. Wet days have recorded precipitation "
        "greater than 0 mm, including rain or snow. "
        "Closed days are excluded."
    )

    # ---------------------------------------
    # 4. PRECIPITATION SUMMARY TABLE
    # ---------------------------------------

    with st.expander("View Precipitation Summary Data"):

        summary_table = precipitation_summary.copy()

        # Order categories
        summary_table["precipitation_category"] = (
            pd.Categorical(
                summary_table["precipitation_category"],
                categories=["Dry", "Wet"],
                ordered=True
            )
        )

        summary_table = summary_table.sort_values(
            ["store_name", "precipitation_category"]
        )

        st.dataframe(
            summary_table.rename(
                columns={
                    "store_name": "Store",
                    "precipitation_category": "Condition",
                    "average_measure": "Average per Open Day",
                    "open_days": "Open Days"
                }
            ),
            hide_index=True,
            use_container_width=True
        )


# TAB 5: STORE EFFICIENCY
with tabs[4]:

    st.header("Store Efficiency")


# TAB 6: FORECASTING
with tabs[5]:

    st.header("Forecasting")
