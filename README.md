# Gull-grind-dashboard
## What the app does
The app provides a way to explore sales data for Gull & Grind from the years 2022 to 2025, across five different stores. There is also a forecast of 2026 sales data available.
## How to use each page
Universal filters are present to allow selection of wanted store(s), date range, as well as measure of interest.

Overview: Provides general information for selected store(s) as well as a map for each store's location.

Sales Trends: Change aggregation type to see how a selected measure was performing.

Sales Patterns: View selected measure in five different bin types; day of week, month, holiday, festival, and Brock session. 

Weather Analysis: View selected measure against temperature in a scatter plot, with an optional trend line. Change the temperature threshold to view how the average of the selected measure changes based on the set threshold. 

Store Efficiency: Select the desired efficiency metric, either total sales/customer, or customers/staff hour. 

Forecasting: Change the temperature bar to add up to +/- 5 to the existing temperatures in the June-August forecast calculation. Allows the user to see how temperature effects the forecast in the summer months. 

Select between viewing the weekly or monthly 2026 forecasted sales, alongside the 2025 actual sales.
## Forecast method and model fit 
The model was fit using a LASSO regression. The tuning parameters for each model were selected during a validation process. The validation process involved fitting models using 2022-2024 sales data, and validating the models using the held out 2025 data. The tuning parameter which minimized Mean Absolute Percentage Error (MAPE) was chosen for the final model. The overall weekly validation MAPE was 12.2%.

To account for the 3% price increase, predictions on and after April 1st, 2026, were multiplied by 1.03.
## Closed days and missing values
Closed days: In the modelling phase, closed days were simply filtered out leaving only open-day observations. In the forecasting phase, closed day observations were automatically assigned zero sales.

Missing Values - Modelling phase: Missing temperature observations were estimated using time-based linear interpolation between neighbouring observed dates. Since temperature is recorded regionally, interpolation is performed using one temperature observation per calendar date.
The resulting estimates are applied consistently across all stores.

Missing sales and customers were imputed using median values from the 2022-2025 data. Preferably, the median was calculated using a given store's measures from other years on the same weekday and month. If this was unavailable for any measure (possibly due to missing values/closed days), the store-month median was used instead. Missing total sales were then calculated as the previously imputed ice cream, coffee, and food sales.
## AI-use statement
Model used: Copilot
AI was used to generate much of the code for the dashboard's design. I generally guided it to fit my vision, based on the project guidelines.

Though the idea to use LASSO was my own, AI was heavily used in generating the code for the LASSO model creation. It also generated the code for data cleaning. 