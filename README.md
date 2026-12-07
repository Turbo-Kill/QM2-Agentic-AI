# E-Commerce Profitability & Management Decision-Support App

An interactive Streamlit web application for diagnosing e-commerce profitability drivers, reconciling revenue-to-profit financials, simulating what-if operational and pricing interventions, and running goal-seeking analysis.

## Features

- **In-Memory CSV Upload & Validation**: Accepts any compatible e-commerce orders CSV regardless of filename. Cleans city aliases (e.g., `Bangalore` -> `Bengaluru`), validates required columns and types, and keeps uploaded data strictly session-specific in memory without writing to disk.
- **Financial Reconciliation**: Reconciles `Gross Sales -> Discounts -> Net Sales (Pre-Return) -> Refunded Sales (Returns) -> Realized Revenue (Post-Return) -> Product Cost (COGS) -> Delivery Cost -> Return Handling Cost -> Contribution Profit`.
- **Diagnostic Analytics & Management Insights**: Interactive filtering by date, city, category, sales channel, campaign, product, and return status, with dynamic Management Insights and prioritized intervention candidates.
- **What-If, Sensitivity & Goal Seeking**: Models discount adjustments/caps, return-rate reductions, delivery cost reductions, unit cost reductions, return-handling reductions, and optional volume elasticity without double-counting. Goal-seeking distinguishes already-achieved targets, feasible solutions, proven unattainable targets, and unfound solutions.

## Local Setup & Running

1. Create a Python virtual environment and install dependencies:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. Run the Streamlit application using the virtual environment's Python interpreter:
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```
3. Open the local URL shown in the terminal (typically `http://localhost:8501`) and upload a compatible CSV file via the sidebar.

## Environment & Cloud Deployment Notes

- **Local Python version**: Developed and tested locally with **Python 3.14** (`.venv` using Python 3.14.10).
- **Cloud Deployment (Streamlit Community Cloud)**:
  - Push `app.py`, `analytics.py`, `requirements.txt`, `README.md`, and `.gitignore` to GitHub (do **not** commit `orders.csv` or `.venv/`).
  - In Streamlit Community Cloud, select **Python 3.12** (or **3.11 / 3.13**) as the runtime and set `app.py` as the main file path.
