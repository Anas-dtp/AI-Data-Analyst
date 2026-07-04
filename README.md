# InsightIQ – AI Data Analyst

A Streamlit-based app for dataset upload, cleaning, EDA, visualization, statistics, AI insights, prediction, and reporting.

## Run locally

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
streamlit run app.py
```

## Deploy

This project includes deployment files for standard hosts:

- Procfile
- runtime.txt

For platforms such as Render or Heroku, use the project root as the app directory and start command:

```bash
streamlit run app.py --server.port=$PORT --server.address=0.0.0.0
```

## Environment variables

For AI features, provide:

- OPENAI_API_KEY
- AI_PROVIDER=openai
