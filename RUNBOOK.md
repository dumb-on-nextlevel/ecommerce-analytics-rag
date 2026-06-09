# Runbook

Quick fixes for common setup and runtime issues.

## Streamlit Page Cannot Be Reached

Start the app from the project folder:

```bash
source .venv/bin/activate
streamlit run app.py
```

Then open:

```text
http://localhost:8501
```

## Ollama Connection Error

Make sure Ollama is running:

```bash
ollama serve
```

Check that the model exists:

```bash
ollama list
```

If `phi3` is missing:

```bash
ollama pull phi3
```

## First Answer Is Slow

Local models need time to load into memory. The first answer can take 30-90 seconds on smaller machines.

For faster responses, try a smaller Ollama model and set it in the Streamlit sidebar.

## Chroma DB Missing

Rebuild the local vector database:

```bash
python review_vector_db.py ingest
```

The generated folder is:

```text
chroma_review_db/
```

It is intentionally not committed to GitHub.

## Regenerate Data And Chart

```bash
python generate_mock_data.py
python analyze_sales_trend.py
python review_vector_db.py ingest
```

## GitHub Push Authentication

GitHub does not accept account passwords for `git push`.

Use one of these:

- GitHub Desktop
- SSH keys
- a GitHub Personal Access Token with repository access
