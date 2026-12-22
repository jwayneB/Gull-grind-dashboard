import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np

from data_utils import (
    load_data, 
    clean_data,
    get_summary_metrics
)
from forecast_utils import (
    prepare_model_data,
    prepare_2026_predictors,
    adjust_summer_temperature,
    fit_all_final_models,
    predict_all_stores_2026
)


st.set_page_config(
    page_title="Gull & Grind Dashboard",
    layout="wide"
)
st.title("Gull & Grind Café & Creamery")


@st.cache_resource(show_spinner="Validating and fitting store forecast models...")
def get_forecast_models(model_data):
    return fit_all_final_models(model_data)


# Load datasets
sales_raw, stores, calendar = load_data()

# Create working copy
sales = clean_data(sales_raw)

# ---------------------------------------
# PREPARE 2026 FORECAST
# ---------------------------------------

model_data = prepare_model_data(sales)

forecast_predictors = prepare_2026_predictors(
    sales,
    calendar
)

# Fit final models
(
    fitted_models,
    design_information,
    validation_results
) = get_forecast_models(
    model_data
)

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
is_currency_measure = measure_column != "customers"
measure_hover_format = (
    ":$,.2f" if is_currency_measure else ":,.2f"
)
currency_column = st.column_config.NumberColumn(
    format="$%.2f"
)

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
comparison_current_metrics = None
comparable_stores = []

if valid_duration:

    previous_start = start - pd.DateOffset(years=1)
    previous_end = end - pd.DateOffset(years=1)

    # Retrieve equivalent previous-year observations
    previous_sales = sales[
        (sales["store_name"].isin(selected_stores)) &
        (sales["date"] >= previous_start) &
        (sales["date"] <= previous_end)
    ].copy()

    expected_current_dates = pd.date_range(
        start,
        end,
        freq="D"
    )
    expected_previous_dates = pd.date_range(
        previous_start,
        previous_end,
        freq="D"
    )

    for store_name in selected_stores:
        current_dates = pd.DatetimeIndex(
            filtered_sales.loc[
                filtered_sales["store_name"] == store_name,
                "date"
            ].unique()
        )
        previous_dates = pd.DatetimeIndex(
            previous_sales.loc[
                previous_sales["store_name"] == store_name,
                "date"
            ].unique()
        )

        if (
            expected_current_dates.difference(current_dates).empty
            and expected_previous_dates.difference(previous_dates).empty
        ):
            comparable_stores.append(store_name)

    comparison_available = bool(comparable_stores)

    if comparison_available:
        comparison_current_sales = filtered_sales[
            filtered_sales["store_name"].isin(comparable_stores)
        ]
        comparison_previous_sales = previous_sales[
            previous_sales["store_name"].isin(comparable_stores)
        ]
        comparison_current_metrics = get_summary_metrics(
            comparison_current_sales
        )
        previous_metrics = get_summary_metrics(
            comparison_previous_sales
        )


def percent_change(current, previous):

    if pd.isna(previous) or previous == 0:
        return None

    return 100 * (current - previous) / previous


def get_delta(metric):

    if not comparison_available:
        return None

    change = percent_change(
        comparison_current_metrics[metric],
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
            value=f"${current_metrics['total_sales']:,.2f}",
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
            "Year-over-year comparisons are unavailable because "
            "none of the selected stores have complete records "
            "for both periods."
        )
 
    elif len(comparable_stores) < len(selected_stores):

        excluded_stores = sorted(
            set(selected_stores) - set(comparable_stores)
        )
        st.caption(
            "Year-over-year deltas use stores with complete "
            "records in both periods. Current metric values "
            "include all selected stores; excluded from deltas: "
            f"{', '.join(excluded_stores)}."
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

    if is_currency_measure:
        fig.update_yaxes(tickformat="$,.2f")
        fig.update_traces(
            hovertemplate=(
                "%{x|%Y-%m-%d}<br>%{y:$,.2f}"
                "<extra>%{fullData.name}</extra>"
            )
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

    if not is_currency_measure:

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

    if is_currency_measure:
        fig.update_yaxes(tickformat="$,.2f")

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
            column_config=(
                {
                    "Total": currency_column,
                    "Average per Open Day": currency_column
                }
                if is_currency_measure
                else None
            ),
            hide_index=True,
            use_container_width=True
        )


# TAB 4: WEATHER ANALYSIS
with tabs[3]:

    st.header("Weather Analysis")

    st.write(
        "Explore how temperature and precipitation relate "
        "to sales and customer activity across Gull & Grind locations."
    )

    # ---------------------------------------
    # 1. PREPARE DATA
    # ---------------------------------------

    # Include open store-days only
    weather_data = filtered_sales[
        filtered_sales["open"] == 1
    ].copy()

    if weather_data.empty:

        st.info(
            "No open store-days are available for "
            "the selected stores and date range."
        )

    else:

        # Classify precipitation
        weather_data["precipitation_category"] = np.where(
            weather_data["precip_mm"] > 0,
            "Wet",
            "Dry"
        )

        # Define measurement units
        if not is_currency_measure:

            y_label = "Customers (transactions)"

            average_label = (
                "Average Customers per Open Day (transactions)"
            )

        else:

            y_label = "Sales (CAD)"

            average_label = (
                "Average Sales per Open Day (CAD)"
            )

        # ---------------------------------------
        # 2. TEMPERATURE SCATTER PLOT
        # ---------------------------------------

        st.subheader("Temperature and Activity")

        st.write(
            "Examine how the selected measure changes "
            "with daily high temperature."
        )

        show_trendline = st.checkbox(
            "Show Linear Trend Line",
            value=True,
            key="weather_trendline"
        )

        # Use originally observed temperatures
        temperature_data = weather_data[
            weather_data["temp_high_c_missing"] == 0
        ].copy()

        if temperature_data.empty:

            st.info(
                "No observations with originally recorded "
                "temperatures are available."
            )

        else:

            # Only fit lines when sufficient variation exists
            valid_trendline = (
                show_trendline
                and len(temperature_data) >= 3
                and temperature_data["temp_high_c"].nunique() > 1
            )

            fig_temp = px.scatter(
                temperature_data,
                x="temp_high_c",
                y=measure_column,
                color="store_name",
                trendline=(
                    "ols" if valid_trendline else None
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
                    measure_column: measure_hover_format
                },
                opacity=0.6
            )

            fig_temp.update_layout(
                xaxis_title="Daily High Temperature (°C)",
                yaxis_title=y_label,
                legend_title_text="Store"
            )
            if is_currency_measure:
                fig_temp.update_yaxes(tickformat="$,.2f")

            st.plotly_chart(
                fig_temp,
                use_container_width=True
            )

            st.caption(
                "Each point represents one open store-day. "
            )

        # ---------------------------------------
        # 3. TEMPERATURE THRESHOLD ANALYSIS
        # ---------------------------------------

        st.subheader("Temperature Threshold Analysis")

        st.write(
            "Choose a temperature threshold to compare "
            "average activity on cooler and warmer days."
        )

        # Calculate slider boundaries
        min_temp = int(
            np.floor(weather_data["temp_high_c"].min())
        )

        max_temp = int(
            np.ceil(weather_data["temp_high_c"].max())
        )

        if min_temp == max_temp:

            threshold = min_temp

            st.info(
                f"All selected observations have temperatures "
                f"near {threshold}°C."
            )

        else:

            threshold = st.slider(
                "Temperature Threshold (°C)",
                min_value=min_temp,
                max_value=max_temp,
                value=int(np.clip(20, min_temp, max_temp)),
                step=1,
                key="weather_threshold"
            )

        # Classify observations
        weather_data["temperature_category"] = np.where(
            weather_data["temp_high_c"] < threshold,
            f"Below {threshold}°C",
            f"At Least {threshold}°C"
        )

        # Calculate average activity
        threshold_summary = (
            weather_data
            .groupby(
                ["store_name", "temperature_category"],
                as_index=False
            )
            .agg(
                average_measure=(measure_column, "mean"),
                open_days=("date", "count")
            )
        )

        # ---------------------------------------
        # FIX THE Y-AXIS SCALE
        # ---------------------------------------

        possible_thresholds = range(
            min_temp,
            max_temp + 1
        )

        max_average = 0

        for t in possible_thresholds:

            temp_groups = weather_data.assign(
                temp_group=np.where(
                    weather_data["temp_high_c"] < t,
                    "Below",
                    "Above"
                )
            )

            group_averages = (
                temp_groups
                .groupby(["store_name", "temp_group"])[measure_column]
                .mean()
            )

            if not group_averages.empty:
                max_average = max(
                    max_average,
                    group_averages.max()
                )

        fixed_y_max = max_average * 1.1

        # Display threshold comparison
        fig_threshold = px.bar(
            threshold_summary,
            x="temperature_category",
            y="average_measure",
            color="store_name",
            barmode="group",
            title=(
                f"Average Open-Day {selected_measure} "
                f"Below and Above {threshold}°C"
            ),
            labels={
                "temperature_category": "Temperature Category",
                "average_measure": average_label,
                "store_name": "Store"
            },
            category_orders={
                "temperature_category": [
                    f"Below {threshold}°C",
                    f"At Least {threshold}°C"
                ]
            },
            hover_data={
                "average_measure": measure_hover_format,
                "open_days": True
            }
        )

        fig_threshold.update_layout(
            xaxis_title="Temperature Category",
            yaxis_title=average_label,
            legend_title_text="Store",
            yaxis=dict(
                range=[0, fixed_y_max]
            )
        )
        if is_currency_measure:
            fig_threshold.update_yaxes(tickformat="$,.2f")


        st.plotly_chart(
            fig_threshold,
            use_container_width=True
        )

        st.caption(
            f"Each bar shows average {selected_measure.lower()} "
            f"per open day below or at least {threshold}°C. "
        )
        # ---------------------------------------
        # 4. TEMPERATURE SUMMARY TABLE
        # ---------------------------------------

        with st.expander("View Temperature Threshold Data"):

            st.dataframe(
                threshold_summary.rename(
                    columns={
                        "store_name": "Store",
                        "temperature_category": "Temperature Category",
                        "average_measure": "Average per Open Day",
                        "open_days": "Open Days"
                    }
                ),
                column_config=(
                    {"Average per Open Day": currency_column}
                    if is_currency_measure
                    else None
                ),
                hide_index=True,
                use_container_width=True
            )

        # ---------------------------------------
        # 5. WET VS. DRY ANALYSIS
        # ---------------------------------------

        st.subheader("Wet vs. Dry Days")

        st.write(
            "Compare average activity on days with "
            "and without recorded precipitation."
        )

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
                "precipitation_category": "Precipitation Condition",
                "average_measure": average_label,
                "store_name": "Store"
            },
            category_orders={
                "precipitation_category": ["Dry", "Wet"]
            },
            hover_data={
                "average_measure": measure_hover_format,
                "open_days": True
            }
        )

        fig_precip.update_layout(
            xaxis_title="Precipitation Condition",
            yaxis_title=average_label,
            legend_title_text="Store"
        )
        if is_currency_measure:
            fig_precip.update_yaxes(tickformat="$,.2f")

        st.plotly_chart(
            fig_precip,
            use_container_width=True
        )

        st.caption(
            "Each bar represents average activity per "
            "open day."
        )

        # ---------------------------------------
        # 6. PRECIPITATION SUMMARY TABLE
        # ---------------------------------------

        with st.expander("View Precipitation Summary Data"):

            summary_table = precipitation_summary.copy()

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
                column_config=(
                    {"Average per Open Day": currency_column}
                    if is_currency_measure
                    else None
                ),
                hide_index=True,
                use_container_width=True
            )


# TAB 5: STORE EFFICIENCY
with tabs[4]:

    st.header("Store Efficiency")

    st.write(
        "Evaluate revenue per customer, staffing efficiency, "
        "and differences between promotional and ordinary days."
    )

    # ---------------------------------------
    # 1. PREPARE DATA
    # ---------------------------------------

    # Only include open store-days
    efficiency_data = filtered_sales[
        filtered_sales["open"] == 1
    ].copy()

    # Determine selected revenue category
    sales_columns = [
        "total_sales",
        "coffee_sales",
        "ice_cream_sales",
        "food_sales"
    ]

    sales_column = (
        measure_column
        if measure_column in sales_columns
        else "total_sales"
    )

    sales_labels = {
        "total_sales": "Total Sales",
        "coffee_sales": "Coffee Sales",
        "ice_cream_sales": "Ice Cream Sales",
        "food_sales": "Food Sales"
    }

    sales_label = sales_labels[sales_column]

    # ---------------------------------------
    # 2. OVERALL EFFICIENCY METRICS
    # ---------------------------------------

    st.subheader("Overall Efficiency")

    total_revenue = efficiency_data[sales_column].sum()
    total_customers = efficiency_data["customers"].sum()
    total_staff_hours = efficiency_data["staff_hours"].sum()

    sales_per_customer = (
        total_revenue / total_customers
        if total_customers > 0
        else float("nan")
    )

    customers_per_staff_hour = (
        total_customers / total_staff_hours
        if total_staff_hours > 0
        else float("nan")
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            label=f"{sales_label} per Customer",
            value=(
                f"${sales_per_customer:,.2f}"
                if pd.notna(sales_per_customer)
                else "N/A"
            )
        )

    with col2:
        st.metric(
            label="Customers per Staff Hour",
            value=(
                f"{customers_per_staff_hour:,.2f}"
                if pd.notna(customers_per_staff_hour)
                else "N/A"
            )
        )

    st.caption(
        "Efficiency metrics are calculated using ratios "
        "between total sales and total customers," 
        " across selected open store-days."
    )

    # ---------------------------------------
    # 3. STORE EFFICIENCY COMPARISON
    # ---------------------------------------

    st.subheader("Efficiency by Store")

    store_efficiency = (
        efficiency_data
        .groupby("store_name", as_index=False)
        .agg(
            total_revenue=(sales_column, "sum"),
            total_customers=("customers", "sum"),
            total_staff_hours=("staff_hours", "sum")
        )
    )

    store_efficiency["sales_per_customer"] = (
        store_efficiency["total_revenue"]
        / store_efficiency["total_customers"].replace(
            0, float("nan")
        )
    )

    store_efficiency["customers_per_staff_hour"] = (
        store_efficiency["total_customers"]
        / store_efficiency["total_staff_hours"].replace(
            0, float("nan")
        )
    )

    # Select efficiency metric
    efficiency_options = {
        f"{sales_label} per Customer": "sales_per_customer",
        "Customers per Staff Hour": "customers_per_staff_hour"
    }

    selected_efficiency = st.selectbox(
        "Select Efficiency Metric",
        options=list(efficiency_options.keys()),
        key="efficiency_metric"
    )

    efficiency_column = efficiency_options[selected_efficiency]

    if efficiency_column == "sales_per_customer":

        efficiency_label = (
            f"{sales_label} per Customer (CAD/customer)"
        )

    else:

        efficiency_label = (
            "Customers per Staff Hour (transactions/hour)"
        )

    # Create store comparison chart
    fig_efficiency = px.bar(
        store_efficiency,
        x="store_name",
        y=efficiency_column,
        color="store_name",
        title=f"{selected_efficiency} by Store",
        labels={
            "store_name": "Store",
            efficiency_column: efficiency_label
        },
        hover_data={
            efficiency_column: (
                ":$,.2f"
                if efficiency_column == "sales_per_customer"
                else ":,.2f"
            )
        }
    )

    fig_efficiency.update_layout(
        xaxis_title="Store",
        yaxis_title=efficiency_label,
        showlegend=False
    )
    if efficiency_column == "sales_per_customer":
        fig_efficiency.update_yaxes(tickformat="$,.2f")

    st.plotly_chart(
        fig_efficiency,
        use_container_width=True
    )

    st.caption(
        f"Each bar shows {selected_efficiency.lower()} "
        "for a selected store, calculated using the "
        "ratio of totals across its open days."
    )

    # ---------------------------------------
    # 4. PROMOTION ANALYSIS
    # ---------------------------------------

    st.subheader("Promotion Effectiveness")

    st.write(
        "Compare promotional days with ordinary days "
        "on the same weekday at each store."
    )

    # Label promotion status
    efficiency_data["promotion_status"] = (
        efficiency_data["promo"].map({
            0: "No Promotion",
            1: "Promotion"
        })
    )

    weekday_order = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday"
    ]

    # ---------------------------------------
    # 5. CALCULATE PROMOTION AVERAGES
    # ---------------------------------------

    promotion_summary = (
        efficiency_data
        .groupby(
            [
                "store_name",
                "day_of_week",
                "promotion_status"
            ],
            as_index=False
        )
        .agg(
            average_measure=(measure_column, "mean"),
            open_days=("date", "count")
        )
    )

    # Identify store-weekday combinations
    # containing both promotion statuses
    matched_groups = (
        promotion_summary
        .groupby(["store_name", "day_of_week"])[
            "promotion_status"
        ]
        .nunique()
    )

    matched_groups = matched_groups[
        matched_groups == 2
    ].index

    # Retain only matched weekday comparisons
    promotion_summary = (
        promotion_summary
        .set_index(["store_name", "day_of_week"])
        .loc[
            lambda df: df.index.isin(matched_groups)
        ]
        .reset_index()
    )

    # ---------------------------------------
    # 6. PROMOTION COMPARISON CHART
    # ---------------------------------------

    if not is_currency_measure:

        promotion_label = (
            "Average Customers per Open Day (transactions)"
        )

    else:

        promotion_label = (
            "Average Sales per Open Day (CAD)"
        )

    if promotion_summary.empty:

        st.info(
            "No matching promotion and non-promotion "
            "weekdays are available for the selected "
            "stores and date range."
        )

    else:

        fig_promotion = px.bar(
            promotion_summary,
            x="day_of_week",
            y="average_measure",
            color="promotion_status",
            barmode="group",
            facet_row="store_name",
            title=(
                f"Promotion vs. Ordinary Days: "
                f"{selected_measure}"
            ),
            labels={
                "day_of_week": "Day of Week",
                "average_measure": promotion_label,
                "promotion_status": "Promotion Status"
            },
            category_orders={
                "day_of_week": weekday_order,
                "promotion_status": [
                    "No Promotion",
                    "Promotion"
                ]
            },
            hover_data={
                "average_measure": measure_hover_format,
                "open_days": True
            },
            height=max(
                450,
                300 * promotion_summary["store_name"].nunique()
            )
        )
        
        fig_promotion.for_each_annotation(
            lambda a: a.update(
                text=a.text.split("=")[-1]
            )
        )

        fig_promotion.update_layout(
            xaxis_title="Day of Week",
            legend_title_text="Promotion Status"
        )
        if is_currency_measure:
            fig_promotion.update_yaxes(tickformat="$,.2f")

        # ---------------------------------------
        # Y-AXIS FORMATTING
        # ---------------------------------------

        if promotion_summary["store_name"].nunique() == 1:

            # Single store: display normal y-axis title
            fig_promotion.update_yaxes(
                title_text=promotion_label
            )

            fig_promotion.update_layout(
                margin=dict(l=80)
            )

        else:

            # Multiple stores: remove repeated y-axis titles
            fig_promotion.update_yaxes(
                title_text=None
            )

            fig_promotion.update_layout(
                margin=dict(l=60)
            )

            # Display units above the chart
            st.caption(
                f"Y-axis: {promotion_label}"
            )


        st.plotly_chart(
            fig_promotion,
            use_container_width=True
        )

        st.caption(
            "Each pair of bars compares average activity "
            "on promotional and ordinary open days for "
            "the same store and weekday. Only weekdays "
            "with both types of observations are shown. "
        )

    # ---------------------------------------
    # 7. PROMOTION SUMMARY TABLE
    # ---------------------------------------

    with st.expander("View Promotion Summary Data"):

        summary_table = promotion_summary.copy()

        summary_table["day_of_week"] = pd.Categorical(
            summary_table["day_of_week"],
            categories=weekday_order,
            ordered=True
        )

        summary_table["promotion_status"] = pd.Categorical(
            summary_table["promotion_status"],
            categories=["No Promotion", "Promotion"],
            ordered=True
        )

        summary_table = summary_table.sort_values(
            [
                "store_name",
                "day_of_week",
                "promotion_status"
            ]
        )

        st.dataframe(
            summary_table.rename(
                columns={
                    "store_name": "Store",
                    "day_of_week": "Day of Week",
                    "promotion_status": "Promotion Status",
                    "average_measure": "Average per Open Day",
                    "open_days": "Open Days"
                }
            ),
            column_config=(
                {"Average per Open Day": currency_column}
                if is_currency_measure
                else None
            ),
            hide_index=True,
            use_container_width=True
        )


# TAB 6: FORECASTING
with tabs[5]:

    st.header("Forecasting")

    st.write(
        "Daily sales forecasts for 2026 "
        "using store-specific LASSO regression models."
    )

    st.info(
        "Negative raw predictions are floored at $0.00. The model "
        "was fit using historical sales from 2022 to 2025. "
        "Nonnegative forecasts are multiplied by 1.03 once "
        "from April 1 onward to account for the 3% price increase."
    )

    st.subheader("2025 Model Validation")
    st.write(
        "Each store's model is tuned on 2022–2024 and "
        "validated against 2025 weekly sales."
    )

    overall_weekly_mape = np.average(
        validation_results["Validation Weekly MAPE (%)"],
        weights=validation_results["Validation Weeks"]
    )
    st.metric(
        "Overall Weekly MAPE",
        f"{overall_weekly_mape:.1f}%"
    )

    validation_display = validation_results.merge(
        stores[["store_id", "store_name"]],
        on="store_id",
        how="left"
    ).rename(
        columns={
            "store_name": "Store",
            "Validation Weekly MAPE (%)": "Weekly MAPE (%)",
            "Validation Weeks": "Weeks Evaluated"
        }
    )
    validation_display["Weekly MAPE (%)"] = (
        validation_display["Weekly MAPE (%)"].round(1)
    )

    st.dataframe(
        validation_display[
            ["Store", "Weekly MAPE (%)", "Weeks Evaluated"]
        ].sort_values("Store"),
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Weekly MAPE is the average percent error across "
        "2025 store-weeks; the overall result is weighted "
        "by each store's number of valid weeks."
    )

    # ---------------------------------------
    # 1. SUMMER WEATHER SCENARIO
    # ---------------------------------------

    st.subheader("Summer Temperature What-If")
    summer_temperature_change = st.slider(
        "Change typical high temperatures in June–August (°C)",
        min_value=-5.0,
        max_value=5.0,
        value=0.0,
        step=0.5,
        help=(
            "Adjusts typical summer temperatures before "
            "recalculating the 2026 forecast."
        )
    )

    scenario_predictors = adjust_summer_temperature(
        forecast_predictors,
        summer_temperature_change
    )
    scenario_forecast = predict_all_stores_2026(
        fitted_models,
        design_information,
        scenario_predictors
    )

    st.caption(
        f"June–August temperatures are shifted by "
        f"{summer_temperature_change:+.1f}°C; other inputs "
        "stay unchanged. Use 0°C for the typical-weather forecast."
    )

    # ---------------------------------------
    # 2. FILTER DISPLAYED STORES
    # ---------------------------------------

    displayed_forecast = scenario_forecast[
        scenario_forecast["store_name"].isin(
            selected_stores
        )
    ].copy()

    
    # ---------------------------------------
    # 3. DAILY PREDICTIONS
    # ---------------------------------------

    st.subheader("Daily Forecast Data")

    st.dataframe(
        displayed_forecast[
            [
                "date",
                "store_name",
                "open",
                "temp_high_c",
                "precip_mm",
                "preliminary_sales"
            ]
        ].rename(
            columns={
                "date": "Date",
                "store_name": "Store",
                "open": "Open",
                "temp_high_c": "Typical High (°C)",
                "precip_mm": "Typical Precipitation (mm)",
                "preliminary_sales": "Forecast Sales (CAD)"
            }
        ),
        column_config={
            "Forecast Sales (CAD)": currency_column
        },
        hide_index=True,
        use_container_width=True
    )

    # ---------------------------------------
    # 4. STORE-LEVEL FORECAST TOTALS
    # ---------------------------------------

    st.subheader("Forecast Sales by Store")

    forecast_totals = (
        scenario_forecast
        .groupby("store_name", as_index=False)
        .agg(
            forecast_2026=("preliminary_sales", "sum"),
            closed_days=("open", lambda x: (x == 0).sum())
        )
    )

    # Historical 2025 sales
    actual_2025 = sales[
        sales["date"].dt.year == 2025
    ].groupby(
        "store_name",
        as_index=False
    )["total_sales"].sum()

    actual_2025 = actual_2025.rename(
        columns={
            "total_sales": "actual_2025"
        }
    )

    forecast_totals = forecast_totals.merge(
        actual_2025,
        on="store_name",
        how="left"
    )

    forecast_totals["change_percent"] = (
        100
        * (
            forecast_totals["forecast_2026"]
            - forecast_totals["actual_2025"]
        )
        / forecast_totals["actual_2025"]
    )

    st.dataframe(
        forecast_totals[
            forecast_totals["store_name"].isin(
                selected_stores
            )
        ].rename(
            columns={
                "store_name": "Store",
                "forecast_2026": "2026 Forecast (CAD)",
                "closed_days": "Closed Days",
                "actual_2025": "2025 Actual (CAD)",
                "change_percent": "Change vs. 2025 (%)"
            }
        ),
        column_config={
            "2026 Forecast (CAD)": currency_column,
            "2025 Actual (CAD)": currency_column
        },
        hide_index=True,
        use_container_width=True
    )

    # ---------------------------------------
    # 5. 2025 ACTUAL VS. 2026 FORECAST
    # ---------------------------------------

    st.subheader("2025 Actual vs. 2026 Forecast")
    comparison_period = st.radio(
        "Sales totals",
        options=["Weekly", "Monthly"],
        horizontal=True
    )

    actual_comparison = sales.loc[
        (sales["date"].dt.year == 2025)
        & sales["store_name"].isin(selected_stores),
        ["date", "store_name", "total_sales"]
    ].rename(
        columns={"total_sales": "sales"}
    ).copy()
    actual_comparison["comparison_year"] = "2025 Actual"

    forecast_comparison = displayed_forecast[
        ["date", "store_name", "preliminary_sales"]
    ].rename(
        columns={"preliminary_sales": "sales"}
    ).copy()
    forecast_comparison["comparison_year"] = "2026 Forecast"

    comparison_data = pd.concat(
        [actual_comparison, forecast_comparison],
        ignore_index=True
    )

    if comparison_period == "Weekly":
        year_start = (
            comparison_data["date"].dt.to_period("Y").dt.start_time
        )
        comparison_data["period"] = (
            (
                (comparison_data["date"] - year_start).dt.days
                + year_start.dt.day_of_week
            )
            // 7
            + 1
        )
        period_label = "Week of Year (Monday–Sunday)"
    else:
        comparison_data["period"] = (
            comparison_data["date"].dt.month
        )
        period_label = "Month"

    period_sales = (
        comparison_data
        .groupby(
            ["store_name", "comparison_year", "period"],
            as_index=False
        )["sales"]
        .sum()
    )

    fig_comparison = px.line(
        period_sales,
        x="period",
        y="sales",
        color="store_name",
        line_dash="comparison_year",
        markers=True,
        title=(
            f"2025 Actual vs. 2026 Forecast "
            f"by {'Week' if comparison_period == 'Weekly' else 'Month'}"
        ),
        labels={
            "period": period_label,
            "sales": "Sales (CAD)",
            "store_name": "Store",
            "comparison_year": "Series"
        }
    )
    fig_comparison.update_yaxes(tickformat="$,.2f")
    fig_comparison.update_traces(
        hovertemplate=(
            "%{x}<br>%{y:$,.2f}"
            "<extra>%{fullData.name}</extra>"
        )
    )

    if comparison_period == "Weekly":
        fig_comparison.update_xaxes(
            tickmode="linear",
            dtick=4
        )
    else:
        fig_comparison.update_xaxes(
            tickmode="array",
            tickvals=list(range(1, 13)),
            ticktext=[
                "Jan", "Feb", "Mar", "Apr",
                "May", "Jun", "Jul", "Aug",
                "Sep", "Oct", "Nov", "Dec"
            ]
        )

    st.plotly_chart(
        fig_comparison,
        use_container_width=True
    )

    comparison_table = period_sales.pivot(
        index=["store_name", "period"],
        columns="comparison_year",
        values="sales"
    ).reset_index()
    comparison_table.columns.name = None
    comparison_table = comparison_table.rename(
        columns={
            "store_name": "Store",
            "period": period_label,
            "2025 Actual": "2025 Actual (CAD)",
            "2026 Forecast": "2026 Forecast (CAD)"
        }
    )

    with st.expander(f"View {comparison_period.lower()} sales totals"):
        st.dataframe(
            comparison_table,
            column_config={
                "2025 Actual (CAD)": currency_column,
                "2026 Forecast (CAD)": currency_column
            },
            hide_index=True,
            use_container_width=True
        )

    st.caption(
        "Compare each store's 2025 actual sales with its "
        "2026 forecast; the forecast includes the selected "
        "summer-temperature scenario."
    )

    st.subheader("3% Price Increase")
    st.write()
