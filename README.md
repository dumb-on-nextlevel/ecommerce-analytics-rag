# E-commerce Analytics RAG

A Streamlit-based e-commerce analytics app that combines pandas sales metrics, customer review similarity search with ChromaDB, and a local Ollama LLM to answer business questions with supporting dashboard visuals.

## Features

- Generates realistic mock e-commerce sales and customer review data.
- Analyzes monthly revenue by category with pandas.
- Finds the category with the largest month-over-month revenue drop.
- Exports a matplotlib dashboard chart as `trend_analysis.png`.
- Builds a local ChromaDB vector database from review text.
- Retrieves the top 3 most relevant review chunks for a business question.
- Streams answers in Streamlit using a local Ollama model by default.
- Keeps OpenAI support optional for users who prefer hosted models.

## Project Structure

```text
.
|-- app.py
|-- generate_mock_data.py
|-- analyze_sales_trend.py
|-- review_vector_db.py
|-- sales_data.csv
|-- customer_reviews.csv
|-- trend_analysis.png
|-- requirements.txt
|-- .streamlit/config.toml
|-- .env.example
`-- RUNBOOK.md
```

## Requirements

- Python 3.10 or newer
- Ollama for local LLM answers
- The `phi3` Ollama model, or another local model configured in the sidebar

Install Ollama from:

```text
https://ollama.com
```

Pull the local model:

```bash
ollama pull phi3
```

## Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Generate the mock CSV files:

```bash
python generate_mock_data.py
```

Create the sales trend chart:

```bash
python analyze_sales_trend.py
```

Build the local Chroma review database:

```bash
python review_vector_db.py ingest
```

Start Ollama:

```bash
ollama serve
```

In a second terminal, run the app:

```bash
streamlit run app.py
```

Open:

```text
http://localhost:8501
```

## Using The App

Type a business question such as:

- Why did Electronics revenue drop?
- Which category is strongest overall?
- What do reviews say about late delivery?
- Are customer complaints linked to a specific product category?

The app combines sales KPIs, retrieved review chunks, the generated trend chart, and a streamed LLM answer.

## Local LLM Configuration

The app defaults to Ollama:

```text
OLLAMA_MODEL=phi3
OLLAMA_BASE_URL=http://localhost:11434/v1
```

No OpenAI billing is required when using Ollama.

## Optional OpenAI Configuration

If you want hosted OpenAI responses, create Streamlit secrets or environment variables:

```bash
export OPENAI_API_KEY="your_api_key_here"
export OPENAI_MODEL="gpt-4.1-mini"
```

Then choose OpenAI in the app sidebar.

## Data Notes

The dataset is mock data for demonstration and portfolio use. It is designed to look realistic, but it does not represent real customers, orders, or reviews.

## Files Not Committed

The following local artifacts are intentionally ignored:

```text
.venv/
chroma_review_db/
.cache/
.matplotlib/
__pycache__/
```

Recreate `chroma_review_db/` locally with:

```bash
python review_vector_db.py ingest
```

## License

No license has been added yet. Add one before using this as an open-source project.
