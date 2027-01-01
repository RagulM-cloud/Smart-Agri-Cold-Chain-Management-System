# Smart Agri Cold Chain Management System

Smart Agri helps farmers and logistics teams in Tamil Nadu decide when to dispatch produce and where to move it if refrigeration fails. The Python and Streamlit dashboard estimates spoilage risk, maps nearby cold stores, and calculates the fuel cost and emissions of a trip.

[Run locally](#run-locally) · [Explore the dashboard](#explore-the-dashboard) · [How it works](#how-it-works) · [Project files](#project-files)

## A truck breaks down near Erode

Which cold store can take a **5,000 kg load**? The first two results from a sample emergency search show why distance and price alone can be misleading.

| Cold store | Distance from truck | Space available | Rent per kg |
| --- | ---: | ---: | ---: |
| Erode ColdStore 11 | 1.57 km | 13,796 kg | ₹23.83 |
| Erode ColdStore 18 | 8.00 km | 4,413 kg | ₹19.85 |

ColdStore 18 charges less but falls **587 kg short**. ColdStore 11 can take the entire load. The dashboard ranks facilities by distance so the operator can compare capacity and rent before choosing one.

To try it, select **Logistics Manager → Emergency Rescue**, choose **Erode**, and click **Activate Emergency Rescue**. The app simulates the truck's position, so distances can change between runs.

## Run locally

You need Git and Python 3 with `pip` and `venv`. The repository includes the datasets and trained models.

### 1. Get the project

If you already have a local copy, open the folder containing `finalapp.py` and skip to step 2.

```bash
git clone https://github.com/RagulM-cloud/Smart-Agri-Cold-Chain-Management-System.git
cd Smart-Agri-Cold-Chain-Management-System
```

### 2. Create a virtual environment

**Windows with Git Bash**

```bash
python -m venv .venv
source .venv/Scripts/activate
```

<details>
<summary>Windows Command Prompt, macOS or Linux</summary>

**Windows Command Prompt**

```bat
python -m venv .venv
.venv\Scripts\activate.bat
```

**macOS or Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

</details>

### 3. Install dependencies and start the dashboard

```bash
python -m pip install -r requirements.txt
python -m streamlit run finalapp.py
```

Open the **Local URL** printed in the terminal, usually [http://localhost:8501](http://localhost:8501). Press **Ctrl+C** in the terminal to stop the app.

If the app reports missing data or models, run it from the project root. The `data/` and `models/` folders must sit alongside `finalapp.py`.

## Explore the dashboard

Use **Select Your Role** in the sidebar to switch between five dashboards and the calculator.

| View | What to try |
| --- | --- |
| **Farmer** | Select a farm and change the outside temperature or travel time. Watch the risk gauge and dispatch advice change. |
| **Driver** | Set the refrigeration level, then toggle **Simulate AC Breakdown** to compare cargo temperature curves and alerts. |
| **Logistics Manager** | Locate nearby cold stores, compare simulated arrival times with deadlines, or review the trip scorecard. |
| **Warehouse Operator** | Select a warehouse to inspect available space, utilization, rent per kilogram and the seven-day capacity trend. |
| **Policymaker** | Change the date range and compare simulated waste, cost and warehouse utilization across districts. |
| **What-If Calculator** | Test a crop and journey without selecting a farm, or estimate trip cost, travel time and emissions. |

### Try the trip calculator

Open **What-If Calculator → Trip Cost & Emissions Calculator**. Enter **100 km**, **5 km/L**, **₹100/L**, **45 km/h** and a **1,000 kg** load. Click **Calculate Trip Metrics**.

| Fuel needed | Fuel cost | Cost per kg | Travel time | Estimated emissions |
| ---: | ---: | ---: | ---: | ---: |
| 20.0 L | ₹2,000 | ₹2.00 | 2.2 hours | 53.6 kg CO₂ |

The calculator divides distance by fuel efficiency and uses 2.68 kg CO₂ per litre of diesel. The cost covers fuel only. Changing the load to 2,000 kg halves the cost per kilogram while leaving the estimated fuel use unchanged.

## How it works

### Spoilage risk

The Farmer dashboard and the What-If Calculator give equal weight to a scikit-learn Random Forest prediction and a crop-specific rule. The rule increases the score with time in transit and with each degree above 8 °C.

```mermaid
flowchart TD
    A["Crop, temperature and travel time"] --> B["Random Forest"]
    A --> C["Crop-specific rule"]
    B --> D["Average both scores"]
    C --> D
    C -->|"If model prediction fails"| E["Use the rule alone"]
    D --> F["Risk score from 0 to 100"]
    E --> F
    F --> G["Risk level and dispatch advice"]
```

| Score | Risk level | Farmer dashboard advice |
| --- | --- | --- |
| Below 30 | Low | Dispatch now. |
| 30 to below 60 | Moderate | Dispatch within four hours. |
| 60 or above | High | Look for urgent cold storage or a local sale. |

To repeat the report’s example, open **What-If Calculator → Spoilage Risk Calculator** and select **Banana**, **28 °C** and **5 hours**. The demo returned **48.2% (moderate)**. This percentage expresses risk. It does not predict how many kilograms will spoil.

### Storage, routing and demand

- The **emergency map** uses the Haversine formula to rank the five nearest warehouses by straight-line distance. Folium displays each location with available capacity and rent. Road distances can differ.
- The **route planner** in the dashboard simulates delivery schedules. The separate [vehicle routing module](optimization_vrp.py) uses Google OR-Tools to model truck capacity and store delivery deadlines.
- The [**demand forecast**](ai_models.py) uses XGBoost to estimate next-day demand from a store ID, the day of the week and two days of sales. The demo simulates those two days using the store's average demand.

## Project files

| Path | Purpose |
| --- | --- |
| [`finalapp.py`](finalapp.py) | Streamlit entry point, role selection, Plotly charts and interactive maps |
| [`data/`](data/) | Six CSV files covering farmers, warehouses, retail stores, sales history, trucks and drivers |
| [`models/`](models/) | Saved spoilage and demand models, plus crop and store encoders loaded with Joblib |
| [`ai_models.py`](ai_models.py) | Prediction functions for individual crops, product batches and store demand |
| [`optimization_vrp.py`](optimization_vrp.py) | Distance matrix, vehicle routing constraints and trip metrics |
| [`requirements.txt`](requirements.txt) | Python dependencies for local setup |

## Scope and next steps

This academic prototype uses pandas and NumPy to process local data. Cargo temperatures, truck positions, delivery schedules and regional performance indicators are simulated. Evaluating the system in the field would require measured trip and spoilage data.

Possible extensions include temperature sensors, live traffic data and model evaluation across crops, seasons and districts.

## Project team

**Nagarjune N, Newlin Jasper J and Ragul M**  
Department of Computer Science and Engineering, Sri Krishna College of Technology, Coimbatore  
Supervised by **Ms. A. Gomathy**

*Smart Agri-Cold Chain Supply Logistics Optimization Network* · B.E. Phase I project · October 2026
