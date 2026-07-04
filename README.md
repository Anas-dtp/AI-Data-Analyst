# InsightIQ – AI Data Analyst

Production-style Streamlit app for dataset upload, cleaning, EDA, visualizations, AI insights and reporting.

Quick start

1. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

2. Run the app:

```bash
streamlit run app.py
```

Project layout

- `app.py` — Streamlit entrypoint
- `config.py` — colors and navigation
- `pages/` — page modules
- `utils/` — data loading, cleaning, ML, and reporting utilities
- `assets/` — CSS, icons, and branding assets
- `data/`, `uploads/`, `reports/` — storage folders

Useful tips

- For AI-generated summaries and Ask AI, set an OpenAI API key in your environment before launching the app.
- After uploading a dataset, use the Cleaning page to fix missing values or standardize column types before modeling.
- To generate richer reports, train a model in the Prediction page first so PDF exports can include ROC curves, confusion matrices, and feature-importance plots.
- In the Reports page, you can choose ascending or descending feature-importance ordering and optionally download per-model CSV files or a ZIP bundle of them.
- If Plotly export images are not available, the PDF will still generate with the text-based sections and skip the chart images gracefully.
