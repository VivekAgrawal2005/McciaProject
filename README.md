# FMCG Forecast & Reorder MVP

This repo contains a minimal end-to-end pipeline for FMCG demand forecasting and inventory reorder planning, plus a small Streamlit UI for presentation.

Files:
- `forecast_inventory.py` — main pipeline (pandas + numpy). Run with `--input_dir` and `--output_dir`.
- `streamlit_app.py` — simple UI to run the pipeline and inspect/download results.
- `requirements.txt` — Python dependencies.

Grok / xAI summary support:
- Set your API key in the environment as `XAI_API_KEY`.
- Or add it in Streamlit via the sidebar input.
- Or create `.streamlit/secrets.toml` with `XAI_API_KEY="your_key_here"`.

How to run:

1. Create and activate a virtual environment (optional but recommended):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install requirements:
```powershell
pip install -r requirements.txt
```

3. Place input CSVs into a folder (example: `CSVs`) with the expected filenames:
- `sales_history.csv`
- `inventory_snapshot.csv`
- `sku_master.csv`
- `promotions_calendar.csv`
- `festive_calendar.csv`

4. Run Streamlit UI (recommended for presentation):
```powershell
streamlit run streamlit_app.py
```

In the app, use the sidebar to either paste your Grok key, load it from `XAI_API_KEY`, or read it from `.streamlit/secrets.toml`.

To store the key locally, create this file:
```toml
C:\Users\vivek\OneDrive\Desktop\cursor projects\Miccia\.streamlit\secrets.toml
XAI_API_KEY="your_key_here"
```

The UI can then generate a judge-friendly summary from the output CSV files and let you download it as `rag_project_summary.txt`.

Or run the pipeline directly:
```powershell
python forecast_inventory.py --input_dir "CSVs" --output_dir "CSVs"
```

Outputs (written to `--output_dir`):
- `forecast.csv`
- `reorder_plan.csv`
- `sku_classification.csv`
- `stockout_analysis.csv`

If you want, I can create a short slide-ready CSV summary or package this into a ZIP for handing over to judges.
