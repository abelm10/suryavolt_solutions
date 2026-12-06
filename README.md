# Suryavolt Bengaluru Fleet Advisor

An evidence-led fleet analytics and showroom planning project for Suryavolt residential power systems. It normalizes 54 devices of telemetry, surfaces battery, overload, solar, and outage signals, and powers a Streamlit advisor for customer proposals.

## Data and run sequence

Keep the raw, read-only dataset at `D:\silent_fleet_data\silent_fleet_data` with `devices.csv`, `catalogue.csv`, and `telemetry\`. From PowerShell, run these commands from the project root:

```powershell
python -m pip install pandas pyarrow matplotlib streamlit
python src\01_clean_and_merge.py
python src\02_deep_diagnostics.py
python src\03_make_slide_charts.py
streamlit run app\sales_tool.py
```

The cleaning step writes `outputs\clean_fleet.parquet` and fleet CSV reports. Diagnostics use those reports and the raw legacy telemetry to create the fault, outage, and lead-acid health CSVs. The chart generator saves the two 300-DPI slide images under `outputs\charts\`. The showroom app reads the catalogue, device inventory, and `outputs\fleet_summary.csv`.

## Planning assumptions

- **BESCOM FY26–27 LT-1 Domestic model:** ₹5.80/kWh energy, ₹0.35/kWh P&G surcharge, ₹150/kW/month fixed charge, and a ₹25/kW/month solar rebate. Electricity tax is modeled at 9% of energy plus fixed charges.
- **PM Surya Ghar central subsidy:** ₹30,000 per kW for the first two kW, ₹18,000 for the third kW, capped at ₹78,000 for residential systems.
- **Gruha Jyothi estimate:** When enabled, the advisor assumes a ₹0 monthly grid bill for inferred usage at or below 200 units/month. Confirm current program eligibility and the customer’s beneficiary status before quoting.
- **Solar yield planning:** 120 kWh per kWp per month, used as an estimate derived from Suryavolt Bengaluru fleet telemetry; actual production depends on site and system conditions.

These are planning inputs for estimates, not a substitute for current tariff orders, scheme terms, or a site assessment.




<img width="1917" height="876" alt="image" src="https://github.com/user-attachments/assets/f474baf7-5d96-4416-ad10-d83c16717c19" />
<img width="1475" height="865" alt="image" src="https://github.com/user-attachments/assets/1b36bf11-0e27-4a66-a6a0-48e98af759b4" />

